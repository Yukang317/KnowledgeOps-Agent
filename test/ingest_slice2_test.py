"""阶段 8.1 切片 2 测试 — 内容哈希、去重/同名分支、db 迁移与查询（纯 mock）。

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/ingest_slice2_test.py
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import ValidationError
from fastapi import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db
from agent import task_store
from agent.subgraphs.ingest import nodes
from agent.subgraphs.ingest.graph import build_ingest_graph
from agent.subgraphs.ingest.state import Proposal, compute_content_hash


VALID_PROPOSAL = {
    "title": "RAG 架构学习笔记",
    "category": "技术笔记",
    "tags": ["RAG", "检索"],
    "summary": "一份学习笔记",
    "should_ingest": True,
    "confidence": 0.85,
    "reason": "内容完整",
    "chunk_strategy": "markdown",
    "parent_size": 2048,
    "parent_overlap": 128,
    "child_size": 512,
    "child_overlap": 64,
}


class FakeSlot:
    """测试用内存任务表（与切片 1 测试同结构）。"""

    def __init__(self):
        self.tasks: dict[str, dict] = {}

    def get_task(self, task_id: str):
        task = self.tasks.get(task_id)
        return copy.deepcopy(task) if task else None

    def update_task(
        self,
        task_id: str,
        *,
        status=None,
        current_node=None,
        payload_patch=None,
        error=None,
    ):
        task = self.tasks.get(task_id)
        if task is None:
            return None
        if status is not None:
            task["status"] = status
        if current_node is not None:
            task["current_node"] = current_node
        if payload_patch is not None:
            task.setdefault("payload", {})
            task["payload"].update(copy.deepcopy(payload_patch))
        if error is not None:
            task["error"] = error
        return copy.deepcopy(task)


def make_initial_task(slot: FakeSlot, task_id: str = "t1", filename: str = "demo.md") -> dict:
    """建一条待运行任务行；默认文件名 demo.md。"""
    task = {
        "task_id": task_id,
        "job_id": task_id,
        "agent": "ingest",
        "filename": filename,
        "object_key": f"documents/2026/12/{filename}",
        "file_md5": "md5-demo",
        "status": task_store.STATUS_PENDING,
        "current_node": None,
        "payload": {"file_size": 5, "file_type": ".md", "progress": []},
        "error": None,
        "created_at": "2026-12-25 00:00:00",
        "updated_at": "2026-12-25 00:00:00",
    }
    slot.tasks[task_id] = task
    return task


def initial_state(task: dict) -> dict:
    """从任务行构造图首次 invoke 的初始 state。"""
    return {
        "task_id": task["task_id"],
        "job_id": task["job_id"],
        "filename": task["filename"],
        "object_key": task["object_key"],
        "staging_key": f"staging/test/{task['filename']}",
        "file_md5": task["file_md5"],
        "file_type": ".md",
        "file_size": 5,
        "progress": [],
    }


def doc_row(
    filename: str = "old.md",
    object_key: str = "documents/2026/11/old.md",
    content_hash: str = "h-old",
) -> dict:
    """模拟 db 查询返回的一条 documents 台账 dict。"""
    return {
        "id": 1,
        "filename": filename,
        "file_type": ".md",
        "file_size": 10,
        "object_key": object_key,
        "file_md5": "md5-old",
        "content_hash": content_hash,
        "parent_count": 1,
        "child_count": 2,
        "created_at": "2026-11-01 00:00:00",
    }


class FakeCursor:
    """记录执行过的 SQL/参数，按配置返回一行或多行。"""

    def __init__(self, captured: list, row=None, rows=None):
        self.captured = captured
        self._row = row
        self._rows = rows or []

    def execute(self, sql, params=None):
        self.captured.append((sql, params))

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeConn:
    """包一层假连接，cursor() 每次给同一个 FakeCursor。"""

    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def commit(self):
        pass

    def close(self):
        pass


class ContentHashTest(unittest.TestCase):
    """content_hash 归一化规则（规格 3.1）。"""

    def test_length_and_hex(self):
        h = compute_content_hash("你好 RAG")
        self.assertEqual(len(h), 64)
        self.assertEqual(h, h.lower())
        int(h, 16)

    def test_crlf_and_cr_match_lf(self):
        self.assertEqual(compute_content_hash("a\r\nb"), compute_content_hash("a\nb"))
        self.assertEqual(compute_content_hash("a\rb"), compute_content_hash("a\nb"))

    def test_nfc_equivalent_forms_match(self):
        # U+00E9（é 预组合）与 e + U+0301（组合重音）在 NFC 后相同
        self.assertEqual(
            compute_content_hash("\u00e9"),
            compute_content_hash("e\u0301"),
        )

    def test_trailing_two_spaces_are_not_stripped(self):
        # Markdown 行尾两个空格可能是硬换行，不能被当成空白吞掉
        self.assertNotEqual(
            compute_content_hash("line  \nnext"),
            compute_content_hash("line\nnext"),
        )

    def test_different_content_differs(self):
        self.assertNotEqual(compute_content_hash("内容 A"), compute_content_hash("内容 B"))


class ProposalSlice2Test(unittest.TestCase):
    """切片 2 补的跨字段校验：child_size <= parent_size。"""

    def test_child_larger_than_parent_rejected(self):
        bad = dict(VALID_PROPOSAL, parent_size=512, parent_overlap=128, child_size=1024)
        with self.assertRaises(ValidationError):
            Proposal.model_validate(bad)

    def test_child_equal_parent_allowed(self):
        ok = dict(VALID_PROPOSAL, parent_size=512, parent_overlap=128, child_size=512, child_overlap=64)
        proposal = Proposal.model_validate(ok)
        self.assertEqual(proposal.child_size, 512)


class TaskStatusTest(unittest.TestCase):
    """切片 2 新增终态常量。"""

    def test_skipped_constant(self):
        self.assertEqual(task_store.STATUS_SKIPPED, "skipped")


class DbSlice2Test(unittest.TestCase):
    """db.py 迁移与查询（不连真实 PG，只检查 SQL 与参数）。"""

    def test_init_db_adds_content_hash_column_and_partial_unique_index(self):
        captured: list = []
        cursor = FakeCursor(captured)
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            db.init_db()
        sql_all = "\n".join(sql for sql, _ in captured)
        self.assertIn("content_hash", sql_all)
        self.assertIn("ADD COLUMN IF NOT EXISTS content_hash", sql_all)
        self.assertIn("idx_documents_content_hash_unique", sql_all)
        self.assertIn("WHERE content_hash <> ''", sql_all)

    def test_save_document_writes_content_hash(self):
        captured: list = []
        cursor = FakeCursor(captured, row=(7,))
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            doc_id = db.save_document(
                "a.md", ".md", 10, "documents/2026/12/a.md", "md5",
                1, 2, content_hash="hash-a",
            )
        self.assertEqual(doc_id, 7)
        sql, params = captured[0]
        self.assertIn("content_hash", sql)
        self.assertIn("hash-a", params)

    def test_save_document_default_hash_is_empty_for_old_callers(self):
        captured: list = []
        cursor = FakeCursor(captured, row=(8,))
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            db.save_document("a.md", ".md", 10, "k", "md5", 1, 2)
        _, params = captured[0]
        self.assertIn("", params)

    def test_get_latest_by_content_hash_empty_returns_none_without_query(self):
        with patch("db._get_conn") as conn_cls:
            self.assertIsNone(db.get_latest_document_by_content_hash(""))
            conn_cls.assert_not_called()

    def test_get_latest_by_content_hash_maps_row(self):
        captured: list = []
        row = (1, "old.md", ".md", 10, "documents/2026/11/old.md", "md5-old",
               "h-old", 1, 2, "2026-11-01 00:00:00")
        cursor = FakeCursor(captured, row=row)
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            result = db.get_latest_document_by_content_hash("h-old")
        self.assertEqual(result["content_hash"], "h-old")
        self.assertEqual(result["object_key"], "documents/2026/11/old.md")
        sql, params = captured[0]
        self.assertIn("WHERE content_hash = %s", sql)
        self.assertEqual(params, ("h-old",))

    def test_get_latest_by_filename_maps_row(self):
        captured: list = []
        row = (1, "notes.md", ".md", 10, "documents/2026/11/notes.md", "md5-old",
               "h-old", 1, 2, "2026-11-01 00:00:00")
        cursor = FakeCursor(captured, row=row)
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            result = db.get_latest_document_by_filename("notes.md")
        self.assertEqual(result["filename"], "notes.md")
        sql, params = captured[0]
        self.assertIn("WHERE filename = %s", sql)
        self.assertIn("ORDER BY created_at DESC", sql)
        self.assertEqual(params, ("notes.md",))

    def test_list_documents_returns_content_hash(self):
        captured: list = []
        rows = [(1, "a.md", ".md", 10, "k", "md5", "hash-a", 1, 2, "2026-12-29")]
        cursor = FakeCursor(captured, rows=rows)
        with patch("db._get_conn", return_value=FakeConn(cursor)):
            docs = db.list_documents()
        self.assertEqual(docs[0]["content_hash"], "hash-a")


class ClassifyDedupTest(unittest.TestCase):
    """dedup 优先级分支（规格 3.2）：内容重复 > 同名 upsert > 新文档。"""

    def test_content_hash_match_wins_over_filename(self):
        # 内容相同的文档与同名文档同时存在，也必须按内容重复处理（优先级 1 > 2）
        with patch.object(nodes, "_find_document_by_content_hash", return_value=doc_row(
            filename="other.md", object_key="documents/2026/10/other.md", content_hash="h-same",
        )) as by_hash, patch.object(nodes, "_find_document_by_filename", return_value=doc_row()) as by_name:
            result = nodes._classify_dedup("h-same", "demo.md", "documents/2026/12/demo.md")
        self.assertTrue(result["matched"])
        self.assertEqual(result["matched_filename"], "other.md")
        self.assertEqual(result["matched_object_key"], "documents/2026/10/other.md")
        self.assertEqual(result["content_hash"], "h-same")
        by_hash.assert_called_once_with("h-same")
        by_name.assert_not_called()

    def test_filename_match_is_updated(self):
        old = doc_row(filename="demo.md", object_key="documents/2026/11/demo.md", content_hash="h-old")
        with patch.object(nodes, "_find_document_by_content_hash", return_value=None), \
                patch.object(nodes, "_find_document_by_filename", return_value=old):
            result = nodes._classify_dedup("h-new", "demo.md", "documents/2026/12/demo.md")
        self.assertFalse(result["matched"])
        self.assertEqual(result["write_mode"], "updated")
        self.assertEqual(result["target_object_key"], "documents/2026/11/demo.md")
        self.assertEqual(result["matched_filename"], "demo.md")
        self.assertEqual(result["content_hash"], "h-new")

    def test_nothing_matched_is_new(self):
        with patch.object(nodes, "_find_document_by_content_hash", return_value=None), \
                patch.object(nodes, "_find_document_by_filename", return_value=None):
            result = nodes._classify_dedup("h-new", "fresh.md", "documents/2026/12/fresh.md")
        self.assertFalse(result["matched"])
        self.assertEqual(result["write_mode"], "new")
        self.assertEqual(result["target_object_key"], "documents/2026/12/fresh.md")
        self.assertIsNone(result["matched_filename"])


class DedupGraphTest(unittest.TestCase):
    """dedup 节点接入图后的行为：重复直接 skipped 结束；不重复继续 propose。"""

    def _base_patches(self, slot: FakeSlot):
        return [
            patch.object(nodes.task_store, "get_task", side_effect=slot.get_task),
            patch.object(nodes.task_store, "update_task", side_effect=slot.update_task),
            patch.object(nodes, "_minio_exists", return_value=True),
            patch.object(nodes, "_fetch_file_bytes", return_value=b"hello"),
            patch.object(nodes, "_parse_document_bytes", return_value="# 标题\n\n正文内容"),
            patch.object(
                nodes, "_delete_staging_file",
                return_value={"deleted": True, "key": "staging/test/demo.md"},
            ),
        ]

    def test_duplicate_content_ends_skipped_without_llm(self):
        slot = FakeSlot()
        task = make_initial_task(slot)
        graph = build_ingest_graph(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}
        llm = MagicMock(return_value=SimpleNamespace(content=json.dumps(VALID_PROPOSAL)))
        patches = self._base_patches(slot) + [
            patch.object(nodes, "invoke_llm", llm),
            patch.object(nodes, "_find_document_by_content_hash", return_value=doc_row(
                filename="existing.md", object_key="documents/2026/10/existing.md",
            )),
            patch.object(nodes, "_find_document_by_filename", return_value=None),
        ]
        for p in patches:
            p.start()
        try:
            out = graph.invoke(initial_state(task), config=cfg)
            self.assertNotIn("__interrupt__", out)
            self.assertEqual(slot.tasks["t1"]["status"], "skipped")
            payload = slot.tasks["t1"]["payload"]
            self.assertTrue(payload["dedup"]["matched"])
            self.assertEqual(payload["dedup"]["matched_filename"], "existing.md")
            self.assertEqual(
                [p["node"] for p in payload["progress"]],
                ["intake", "analyze", "dedup"],
            )
            llm.assert_not_called()
            self.assertNotIn("proposal", payload)
        finally:
            for p in patches:
                p.stop()

    def test_new_file_goes_dedup_then_propose(self):
        slot = FakeSlot()
        task = make_initial_task(slot)
        graph = build_ingest_graph(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}
        patches = self._base_patches(slot) + [
            patch.object(nodes, "_find_document_by_content_hash", return_value=None),
            patch.object(nodes, "_find_document_by_filename", return_value=None),
            patch.object(
                nodes, "invoke_llm",
                return_value=SimpleNamespace(content=json.dumps(VALID_PROPOSAL, ensure_ascii=False)),
            ),
        ]
        for p in patches:
            p.start()
        try:
            out = graph.invoke(initial_state(task), config=cfg)
            self.assertIn("__interrupt__", out)
            payload = slot.tasks["t1"]["payload"]
            self.assertEqual(payload["dedup"]["write_mode"], "new")
            self.assertEqual(
                [p["node"] for p in payload["progress"]],
                ["intake", "analyze", "dedup", "survey", "propose"],
            )
            self.assertEqual(slot.tasks["t1"]["status"], "waiting_confirm_1")
        finally:
            for p in patches:
                p.stop()


class ConfirmPatchApiTest(unittest.TestCase):
    """confirm 接口 proposal_patch 白名单与校验（非法编辑 400 且不启动恢复线程）。"""

    def _call(self, proposal_patch, decision="ok", status=task_store.STATUS_WAITING_CONFIRM_1):
        import app as app_module

        task = {
            "task_id": "t1",
            "filename": "demo.md",
            "status": status,
            "payload": {"proposal": copy.deepcopy(VALID_PROPOSAL)},
        }
        req = app_module.IngestConfirmRequest(decision=decision, proposal_patch=proposal_patch)
        with patch.object(app_module.task_store, "get_task", return_value=task), \
                patch.object(app_module, "_start_ingest_thread", return_value=True) as starter:
            result = app_module.confirm_ingest_task("t1", req)
        return result, starter, task

    def test_valid_patch_passed_to_resume(self):
        result, starter, _ = self._call({"title": "人工改过的标题", "child_size": 256})
        self.assertTrue(result["ok"])
        starter.assert_called_once()
        resume_value = starter.call_args.kwargs["resume_value"]
        self.assertEqual(resume_value["decision"], "ok")
        self.assertEqual(resume_value["proposal_patch"]["title"], "人工改过的标题")

    def test_readonly_or_unknown_key_rejected_400(self):
        for key in ("confidence", "reason", "unknown_key"):
            with self.subTest(key=key):
                with self.assertRaises(HTTPException) as ctx:
                    self._call({key: 0.5})
                self.assertEqual(ctx.exception.status_code, 400)

    def test_invalid_overlap_rejected_400(self):
        with self.assertRaises(HTTPException) as ctx:
            self._call({"parent_overlap": 2048})
        self.assertEqual(ctx.exception.status_code, 400)

    def test_child_size_larger_than_parent_rejected_400(self):
        with self.assertRaises(HTTPException) as ctx:
            self._call({"parent_size": 512, "parent_overlap": 128, "child_size": 1024})
        self.assertEqual(ctx.exception.status_code, 400)

    def test_patch_at_hitl_2_rejected_400(self):
        with self.assertRaises(HTTPException) as ctx:
            self._call({"title": "x"}, status=task_store.STATUS_WAITING_CONFIRM_2)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_discard_with_patch_rejected_400(self):
        with self.assertRaises(HTTPException) as ctx:
            self._call({"title": "x"}, decision="discard")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_non_object_patch_rejected_400(self):
        with self.assertRaises(HTTPException) as ctx:
            self._call(["title", "x"])
        self.assertEqual(ctx.exception.status_code, 400)


class HitlPatchGraphTest(unittest.TestCase):
    """HITL#1 带 patch 恢复后：apply 用新参数，payload 保留 original 和 edited_fields。"""

    def test_patch_applied_and_recorded(self):
        slot = FakeSlot()
        task = make_initial_task(slot)
        graph = build_ingest_graph(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}
        text = "# 标题\n\n段落一内容。\n\n## 小节\n\n段落二内容。"
        patches = [
            patch.object(nodes.task_store, "get_task", side_effect=slot.get_task),
            patch.object(nodes.task_store, "update_task", side_effect=slot.update_task),
            patch.object(nodes, "_minio_exists", return_value=True),
            patch.object(nodes, "_fetch_file_bytes", return_value=b"hello"),
            patch.object(nodes, "_parse_document_bytes", return_value=text),
            patch.object(nodes, "_find_document_by_content_hash", return_value=None),
            patch.object(nodes, "_find_document_by_filename", return_value=None),
            patch.object(
                nodes, "invoke_llm",
                return_value=SimpleNamespace(content=json.dumps(VALID_PROPOSAL, ensure_ascii=False)),
            ),
            patch.object(nodes, "_delete_staging_file", return_value={"deleted": True}),
        ]
        for p in patches:
            p.start()
        try:
            graph.invoke(initial_state(task), config=cfg)
            self.assertEqual(slot.tasks["t1"]["status"], "waiting_confirm_1")
            out = graph.invoke(
                Command(resume={
                    "decision": "ok",
                    "proposal_patch": {
                        "title": "人工改过的标题",
                        "parent_size": 1024,
                        "child_size": 256,
                        "child_overlap": 32,
                    },
                }),
                config=cfg,
            )
            self.assertIn("__interrupt__", out)
            payload = slot.tasks["t1"]["payload"]
            self.assertEqual(slot.tasks["t1"]["status"], "waiting_confirm_2")
            self.assertEqual(payload["proposal"]["title"], "人工改过的标题")
            self.assertEqual(payload["proposal"]["child_size"], 256)
            self.assertEqual(payload["proposal_original"]["title"], VALID_PROPOSAL["title"])
            self.assertEqual(
                payload["proposal_edited_fields"],
                ["title", "parent_size", "child_size", "child_overlap"],
            )
            # apply 使用的是编辑后的切分参数
            self.assertEqual(payload["staging"]["parent_size"], 1024)
            self.assertEqual(payload["staging"]["child_size"], 256)
            self.assertEqual(payload["staging"]["child_overlap"], 32)
            self.assertEqual(payload["staging"]["write_mode"], "new")
        finally:
            for p in patches:
                p.stop()


class UpsertFlowTest(unittest.TestCase):
    """同名 upsert：复用旧 key、content_hash 透传、verify 用 commit_result.object_key。"""

    def test_graph_upsert_uses_old_key_through_commit_and_verify(self):
        slot = FakeSlot()
        task = make_initial_task(slot, filename="demo.md")
        old = doc_row(filename="demo.md", object_key="documents/2026/11/demo.md", content_hash="h-old")
        graph = build_ingest_graph(checkpointer=MemorySaver())
        cfg = {"configurable": {"thread_id": "t1"}}
        commit_calls = []
        verify_calls = []

        def fake_commit(*args, **kwargs):
            commit_calls.append((args, kwargs))
            return {
                "ok": True,
                "status": "updated",
                "object_key": "documents/2026/11/demo.md",
                "file_md5": "md5-demo",
                "content_hash": kwargs.get("content_hash", ""),
                "parent_count": 1,
                "child_count": 2,
                "bm25_updated": True,
                "message": "索引完成",
            }

        def fake_verify(*args, **kwargs):
            verify_calls.append(args)
            return {"ok": True, "checks": {"pg_found": True, "milvus_ok": True}}

        patches = [
            patch.object(nodes.task_store, "get_task", side_effect=slot.get_task),
            patch.object(nodes.task_store, "update_task", side_effect=slot.update_task),
            patch.object(nodes, "_minio_exists", return_value=True),
            patch.object(nodes, "_fetch_file_bytes", return_value=b"hello"),
            patch.object(nodes, "_parse_document_bytes", return_value="# 标题\n\n正文内容"),
            patch.object(nodes, "_find_document_by_content_hash", return_value=None),
            patch.object(nodes, "_find_document_by_filename", return_value=old),
            patch.object(
                nodes, "invoke_llm",
                return_value=SimpleNamespace(content=json.dumps(VALID_PROPOSAL, ensure_ascii=False)),
            ),
            patch.object(nodes, "_delete_staging_file", return_value={"deleted": True}),
            patch.object(nodes, "_commit_document", side_effect=fake_commit),
            patch.object(nodes, "_verify_document", side_effect=fake_verify),
        ]
        for p in patches:
            p.start()
        try:
            graph.invoke(initial_state(task), config=cfg)
            payload = slot.tasks["t1"]["payload"]
            self.assertEqual(payload["dedup"]["write_mode"], "updated")
            self.assertEqual(payload["dedup"]["target_object_key"], "documents/2026/11/demo.md")

            graph.invoke(Command(resume={"decision": "ok"}), config=cfg)
            payload = slot.tasks["t1"]["payload"]
            self.assertEqual(payload["staging"]["write_mode"], "updated")
            self.assertEqual(payload["staging"]["target_object_key"], "documents/2026/11/demo.md")

            out = graph.invoke(Command(resume={"decision": "ok"}), config=cfg)
            self.assertNotIn("__interrupt__", out)
            self.assertEqual(slot.tasks["t1"]["status"], "succeeded")
            # _commit_document 收到旧 key / content_hash / write_mode=updated
            args, kwargs = commit_calls[0]
            self.assertEqual(args[2], "documents/2026/11/demo.md")
            self.assertEqual(kwargs["write_mode"], "updated")
            self.assertTrue(kwargs["content_hash"])
            # verify 用 commit_result.object_key（旧 key），并且带上 content_hash
            verify_args = verify_calls[0]
            self.assertEqual(verify_args[0], "documents/2026/11/demo.md")
            self.assertTrue(verify_args[-1])
        finally:
            for p in patches:
                p.stop()

    def test_commit_document_passes_target_key_hash_and_force_bm25(self):
        fake_indexer = MagicMock()
        fake_indexer.index_document.return_value = {
            "status": "new",
            "object_key": "documents/2026/11/demo.md",
            "file_md5": "md5-new",
            "file_type": ".md",
            "parent_count": 1,
            "child_count": 2,
            "message": "ok",
        }
        with patch("rag.indexer.DocumentIndexer", return_value=fake_indexer), \
                patch("db.save_document", return_value=1) as save_doc, \
                patch.object(nodes, "_update_bm25", return_value={"updated": True, "chunks": 2}) as upd:
            result = nodes._commit_document(
                "demo.md", b"data", "documents/2026/11/demo.md",
                "md5-new", VALID_PROPOSAL, content_hash="h-new", write_mode="updated",
            )
        self.assertEqual(result["status"], "new")
        idx_call = fake_indexer.index_document.call_args
        self.assertEqual(idx_call.kwargs["object_key"], "documents/2026/11/demo.md")
        self.assertIn("chunk_params", idx_call.kwargs)
        self.assertEqual(save_doc.call_args.kwargs["content_hash"], "h-new")
        # write_mode=updated 时即使 indexer 返回 new，也要 force 先删旧 BM25
        self.assertTrue(upd.call_args.args[2])
        upd.assert_called_once_with("documents/2026/11/demo.md", "md5-new", True)

    def test_update_bm25_removes_old_before_adding_new(self):
        events = []

        class FakeBM25:
            def remove_by_doc_ids(self, ids):
                events.append(("remove", list(ids)))

            def add_chunks(self, contents, doc_ids):
                events.append(("add", list(doc_ids)))

        class FakeVS:
            def query_all(self, **kwargs):
                return [{"child_id": 1, "content": "新子块"}]

        fake_service = SimpleNamespace(
            vector_retriever=SimpleNamespace(vector_store=FakeVS()),
            bm25_index=FakeBM25(),
        )
        with patch.object(nodes, "_get_active_rag_service", return_value=fake_service):
            result = nodes._update_bm25("documents/2026/11/demo.md", "md5-new", True)
        self.assertEqual(result, {"updated": True, "chunks": 1})
        self.assertEqual(events[0], ("remove", ["documents/2026/11/demo.md"]))
        self.assertEqual(events[1][0], "add")

    def test_verify_document_checks_content_hash(self):
        doc = {
            "object_key": "k",
            "file_md5": "md5",
            "content_hash": "h-new",
            "parent_count": 1,
            "child_count": 2,
        }
        fake_vs = SimpleNamespace(get_doc_row_ids=lambda key: {"parent_ids": [1], "child_ids": [2, 3]})
        commit_result = {"status": "updated", "parent_count": 1, "child_count": 2}
        with patch("db.list_documents", return_value=[doc]), \
                patch.object(nodes, "_get_vector_store", return_value=fake_vs), \
                patch.object(nodes, "_get_active_rag_service", return_value=None):
            ok_result = nodes._verify_document("k", "demo.md", "md5", commit_result, "h-new")
            bad_result = nodes._verify_document("k", "demo.md", "md5", commit_result, "h-other")
        self.assertTrue(ok_result["ok"])
        self.assertTrue(ok_result["checks"]["pg_content_hash_match"])
        self.assertFalse(bad_result["ok"])
        self.assertFalse(bad_result["checks"]["pg_content_hash_match"])


class IndexerTargetKeyTest(unittest.TestCase):
    """indexer.index_document 接受可选 object_key：传了就写到指定路径。"""

    def test_passed_object_key_is_used_everywhere(self):
        from rag import indexer as indexer_mod

        idx = indexer_mod.DocumentIndexer.__new__(indexer_mod.DocumentIndexer)
        idx.parser = SimpleNamespace(parse=lambda data, ft: "内容")
        idx.embedder = SimpleNamespace(embed=lambda texts: [[0.1, 0.2] for _ in texts])
        captured = {}

        class FakeVector:
            def get_indexed_doc_md5(self, key):
                # #24 之后 indexer 用单条查询同时判断存在与旧 MD5；这里记录 key 并返回 None（新文档）
                captured["checked_key"] = key
                return None

            def insert_parent_child(self, parents, children):
                captured["insert_path"] = parents[0]["doc_path_name"]
                return {
                    "parent_count": len(parents),
                    "child_count": len(children),
                    "parent_ids": [1],
                    "child_ids": [2],
                }

            def flush(self):
                pass

        class FakeMinio:
            def upload(self, data, key, content_type):
                captured["uploaded_key"] = key

            def exists(self, key):
                return False

        idx.vector_store = FakeVector()
        idx.minio = FakeMinio()
        result = idx.index_document(
            b"\x01", "a.md",
            chunk_params={
                "chunk_strategy": "text",
                "parent_size": 512, "parent_overlap": 0,
                "child_size": 128, "child_overlap": 0,
            },
            object_key="documents/2026/11/a.md",
        )
        self.assertEqual(result["object_key"], "documents/2026/11/a.md")
        self.assertEqual(captured["checked_key"], "documents/2026/11/a.md")
        self.assertEqual(captured["uploaded_key"], "documents/2026/11/a.md")
        self.assertEqual(captured["insert_path"], "documents/2026/11/a.md")


class SseSkippedTest(unittest.TestCase):
    """SSE：终态 skipped 要把 dedup 推出去并立即关闭流。"""

    def test_skipped_event_includes_dedup_and_ends(self):
        import app as app_module

        task = {
            "task_id": "t1",
            "filename": "demo.md",
            "status": task_store.STATUS_SKIPPED,
            "current_node": "dedup",
            "payload": {
                "progress": [{"node": "dedup", "ok": True, "message": "重复"}],
                "dedup": {"matched": True, "matched_filename": "a.md"},
            },
            "error": None,
        }

        async def collect():
            gen = app_module._ingest_events_stream("t1")
            first = await gen.__anext__()
            with self.assertRaises(StopAsyncIteration):
                await gen.__anext__()
            return first

        with patch.object(app_module.task_store, "get_task", return_value=task):
            chunk = asyncio.run(collect())
        data = json.loads(chunk.removeprefix("data: ").strip())
        self.assertEqual(data["status"], "skipped")
        self.assertEqual(data["dedup"]["matched_filename"], "a.md")


if __name__ == "__main__":
    unittest.main(verbosity=2)
