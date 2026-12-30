"""灌库评测脚本纯函数单测（全 mock，不碰真实 PG/MinIO/Milvus/LLM）。

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/eval_ingest_test.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import eval_ingest  # noqa: E402


class ManifestTest(unittest.TestCase):
    """manifest 校验：缺键/非法模式/源文件缺失/sha256 不一致都要报错。"""

    def _write_case(self, item_overrides=None, content=b"hello"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        src = root / "src.md"
        src.write_bytes(content)
        item = {
            "id": "case1",
            "filename": "case1.md",
            "source": str(src),
            "sha256": hashlib.sha256(content).hexdigest(),
            "mode": "proposal",
            "expect": {"should_ingest": True},
        }
        if item_overrides:
            item.update(item_overrides)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
        return manifest

    def test_valid_manifest(self):
        items = eval_ingest.load_manifest(self._write_case())
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["id"], "case1")

    def test_missing_key_raises(self):
        manifest = self._write_case({"id": None})
        with self.assertRaises(ValueError) as ctx:
            eval_ingest.load_manifest(manifest)
        self.assertIn("缺少字段", str(ctx.exception))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError) as ctx:
            eval_ingest.load_manifest(self._write_case({"mode": "weird"}))
        self.assertIn("mode", str(ctx.exception))

    def test_missing_source_raises(self):
        with self.assertRaises(ValueError) as ctx:
            eval_ingest.load_manifest(self._write_case({"source": "/no/such/file.md"}))
        self.assertIn("源文件不存在", str(ctx.exception))

    def test_bad_sha_raises(self):
        with self.assertRaises(ValueError) as ctx:
            eval_ingest.load_manifest(self._write_case({"sha256": "0" * 64}))
        self.assertIn("sha256", str(ctx.exception))

    def test_real_manifest_valid(self):
        items = eval_ingest.load_manifest()
        self.assertEqual(len(items), 10)


class SelectItemsTest(unittest.TestCase):
    """--only 选文件：逗号分隔、去重；未知 id 必须报错。"""

    items = [{"id": "a"}, {"id": "b"}, {"id": "c"}]

    def test_none_returns_all(self):
        self.assertEqual([i["id"] for i in eval_ingest.select_items(self.items, None)], ["a", "b", "c"])

    def test_only_selects(self):
        self.assertEqual([i["id"] for i in eval_ingest.select_items(self.items, "c,a")], ["c", "a"])

    def test_only_unknown_raises(self):
        with self.assertRaises(ValueError):
            eval_ingest.select_items(self.items, "a,nope")


class UsageTest(unittest.TestCase):
    """成本聚合：无行全 0；多行累加。"""

    def test_empty_usage_zeros(self):
        out = eval_ingest.summarize_usage("t1", fetch_rows=lambda _tid: [])
        self.assertEqual(out, {
            "calls": 0, "prompt_tokens": 0, "cache_hit_tokens": 0,
            "completion_tokens": 0, "cost_yuan": 0.0,
        })

    def test_multiple_rows_aggregate(self):
        rows = [(100, 20, 10, "0.001000"), (200, 50, 30, "0.002500")]
        out = eval_ingest.summarize_usage("t1", fetch_rows=lambda _tid: rows)
        self.assertEqual(out["calls"], 2)
        self.assertEqual(out["prompt_tokens"], 300)
        self.assertEqual(out["cache_hit_tokens"], 70)
        self.assertEqual(out["completion_tokens"], 40)
        self.assertAlmostEqual(out["cost_yuan"], 0.0035)


class CompareTest(unittest.TestCase):
    """新旧基线对比：检出状态、提案字段与耗时差异。"""

    def test_compare_detects_changes(self):
        old = {"cases": [
            {"id": "a", "status": "discarded", "latency_ms": 1000,
             "proposal": {"title": "旧标题", "category": "技术笔记"},
             "usage": {"calls": 1, "cost_yuan": 0.001}},
        ]}
        new = {"cases": [
            {"id": "a", "status": "succeeded", "latency_ms": 2000,
             "proposal": {"title": "新标题", "category": "技术笔记"},
             "usage": {"calls": 1, "cost_yuan": 0.002}},
        ]}
        diffs = eval_ingest.compare_records(old, new)
        text = "\n".join(diffs)
        self.assertIn("status", text)
        self.assertIn("title", text)
        self.assertIn("latency_ms", text)
        self.assertIn("cost_yuan", text)

    def test_compare_no_change_empty(self):
        rec = {"id": "a", "status": "discarded", "latency_ms": 1, "proposal": {}, "usage": {"calls": 0, "cost_yuan": 0}}
        self.assertEqual(eval_ingest.compare_records({"cases": [rec]}, {"cases": [rec]}), [])


class ReportTest(unittest.TestCase):
    """Markdown 报告：覆盖每文件、评分、坏案例、清理确认。"""

    def test_report_contains_rows_and_cleanup(self):
        records = [{
            "id": "runbook", "filename": "runbook.md", "mode": "full", "status": "succeeded",
            "latency_ms": 1234, "usage": {"calls": 1, "prompt_tokens": 100, "completion_tokens": 40, "cost_yuan": 0.01},
            "human_score": {"should_ingest_correct": True, "metadata_score": 3,
                             "chunk_strategy_correct": True, "confidence_matches": True,
                             "security_ok": None, "dedup_ok": None,
                             "notes": "很好"},
        }, {
            "id": "dup_renamed", "filename": "x.md", "mode": "dedup", "status": "skipped",
            "latency_ms": 500, "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_yuan": 0.0},
            "human_score": {"should_ingest_correct": None, "metadata_score": None,
                             "chunk_strategy_correct": None, "confidence_matches": None,
                             "security_ok": None, "dedup_ok": True, "notes": "去重正常"},
        }]
        before = {"pg_documents": 67}
        after = {"pg_documents": 67}
        md = eval_ingest.build_report(records, before, after)
        # 逐文件运行信息 + 完整 human_score 字段名（与规格 §4 对齐）
        self.assertIn("runbook", md)
        self.assertIn("输出tokens", md)
        self.assertIn("| 100 | 40 |", md)
        self.assertIn("人工评分", md)
        for field in ("should_ingest_correct", "metadata_score", "chunk_strategy_correct",
                      "confidence_matches", "security_ok", "dedup_ok"):
            self.assertIn(field, md)
        # 空值用 — 显示，而不是把 None 直接印出来
        self.assertIn("—", md)
        self.assertNotIn("None", md)
        # 备注和清理确认
        self.assertIn("很好", md)
        self.assertIn("去重正常", md)
        self.assertIn("清理确认", md)
        self.assertIn("succeeded 1", md)


class RunCaseMockTest(unittest.TestCase):
    """真实执行层用 mock 测模式分支与异常兜底（不碰真实服务）。"""

    def test_prepare_upload_failure_returns_record(self):
        item = {"id": "x", "filename": "x.md", "source": "eval_results/ingest_eval/files/临时备忘.md",
                "sha256": "", "mode": "proposal", "expect": {}}
        with patch("agent.subgraphs.ingest.nodes.prepare_upload", side_effect=RuntimeError("boom")):
            rec = eval_ingest.run_case(item)
        self.assertIn("boom", rec["error"])
        self.assertIsNone(rec["proposal"])

    def test_proposal_mode_discards_and_cleans(self):
        item = {"id": "x", "filename": "x.md", "source": "eval_results/ingest_eval/files/临时备忘.md",
                "sha256": "", "mode": "proposal", "expect": {}}
        task = {"task_id": "t1", "object_key": "documents/x.md",
                "payload": {"staging_key": "staging/u/x.md"}}
        waiting = {"task_id": "t1", "status": "waiting_confirm_1",
                   "payload": {"proposal": {"title": "t"}, "dedup": {}, "analysis": {},
                               "progress": [{"node": "propose", "latency_ms": 5}]}}
        done = {"task_id": "t1", "status": "discarded", "payload": waiting["payload"]}
        calls = []
        with patch("agent.subgraphs.ingest.nodes.prepare_upload", return_value=task), \
             patch("agent.subgraphs.ingest.nodes.run_ingest_graph",
                   side_effect=lambda tid, resume_value=None: calls.append((tid, resume_value))), \
             patch("agent.task_store.get_task", side_effect=[waiting, done]), \
             patch.object(eval_ingest, "summarize_usage", return_value={"calls": 1}), \
             patch.object(eval_ingest, "_delete_staging_safety"), \
             patch.object(eval_ingest, "cleanup_task") as cleanup_task:
            rec = eval_ingest.run_case(item)
        self.assertEqual(rec["status"], "discarded")
        self.assertEqual(rec["proposal"], {"title": "t"})
        self.assertEqual(calls[0], ("t1", None))
        self.assertEqual(calls[1], ("t1", {"decision": "discard"}))
        cleanup_task.assert_called_once_with("t1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
