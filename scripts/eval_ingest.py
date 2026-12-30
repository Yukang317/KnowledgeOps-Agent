"""灌库评测脚本（阶段 8.1 待办 #15）。

做三件事：
  1. 校验 `eval_results/ingest_eval/manifest.json`（源文件存在 + sha256 一致）；
  2. 逐个文件跑真实灌库子图（真实 PG/MinIO/Milvus/LLM），按模式采集提案/去重/完整入库结果；
  3. 清理评测产生的任务、检查点、成本记录和测试文档，输出 run_*.json / 基线 JSON / Markdown 报告。

用法：
  cd personal_assistant
  uv run python scripts/eval_ingest.py --only dup_renamed        # 冒烟单项
  uv run python scripts/eval_ingest.py --baseline                # 跑完整基线
  uv run python scripts/eval_ingest.py --report                  # 用 baseline JSON 重生成 md 报告
  uv run python scripts/eval_ingest.py --compare eval_results/ingest_eval/baseline_20261229.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVAL_DIR = ROOT / "eval_results" / "ingest_eval"
MANIFEST_PATH = EVAL_DIR / "manifest.json"
BASELINE_JSON = EVAL_DIR / "baseline_20261229.json"
BASELINE_MD = EVAL_DIR / "baseline_20261229.md"

REQUIRED_KEYS = ("id", "filename", "source", "sha256", "mode", "expect")
VALID_MODES = {"proposal", "full", "dedup"}


# ── 第一层：纯函数（清单校验 / 成本聚合 / 对比 / 报告） ──────────────────

def resolve_source(item: dict[str, Any]) -> Path:
    """把 manifest 里的 source 解析成绝对路径（相对路径按项目根解析）。"""
    p = Path(item["source"])
    return p if p.is_absolute() else ROOT / p


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, Any]]:
    """读取并校验评测清单；任何不合法直接抛 ValueError（不碰真实服务）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("manifest 顶层必须是数组")
    seen_ids: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("manifest 每条必须是 JSON 对象")
        for key in REQUIRED_KEYS:
            if key not in item or item[key] in (None, ""):
                raise ValueError(f"{item.get('id', '?')}: 缺少字段 {key}")
        cid = item["id"]
        if cid in seen_ids:
            raise ValueError(f"{cid}: id 重复")
        seen_ids.add(cid)
        if item["mode"] not in VALID_MODES:
            raise ValueError(f"{cid}: 非法 mode {item['mode']}")
        src = resolve_source(item)
        if not src.is_file():
            raise ValueError(f"{cid}: 源文件不存在: {src}")
        actual = hashlib.sha256(src.read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"{cid}: sha256 不一致（期望 {item['sha256']}，实际 {actual}）")
    return data


def select_items(items: list[dict[str, Any]], only: str | None) -> list[dict[str, Any]]:
    """按 --only（逗号分隔 id）筛文件；未指定返回全部，未知 id 抛 ValueError。"""
    if not only:
        return list(items)
    by_id = {item["id"]: item for item in items}
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in only.split(","):
        cid = raw.strip()
        if not cid or cid in seen:
            continue
        if cid not in by_id:
            raise ValueError(f"未知评测 id: {cid}")
        seen.add(cid)
        result.append(by_id[cid])
    return result


def _default_usage_rows(task_id: str) -> list[tuple]:
    """默认查 PG：本次任务（session_id=task_id）的 LLM 记账行。"""
    import db

    conn = db._get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT prompt_tokens, cache_hit_tokens, completion_tokens, cost_yuan "
                "FROM llm_usage WHERE session_id = %s",
                (task_id,),
            )
            return cur.fetchall()
    finally:
        conn.close()


def summarize_usage(
    task_id: str,
    fetch_rows: Callable[[str], list[tuple]] | None = None,
) -> dict[str, Any]:
    """聚合某任务的 LLM 调用次数、token 与成本；fetch_rows 可注入用于单测。"""
    rows = (fetch_rows or _default_usage_rows)(task_id)
    prompt = sum(int(r[0]) for r in rows)
    cache = sum(int(r[1]) for r in rows)
    completion = sum(int(r[2]) for r in rows)
    cost = sum((Decimal(str(r[3])) for r in rows), Decimal("0"))
    return {
        "calls": len(rows),
        "prompt_tokens": prompt,
        "cache_hit_tokens": cache,
        "completion_tokens": completion,
        "cost_yuan": float(cost),
    }


def _cases_of(data: dict[str, Any]) -> list[dict[str, Any]]:
    """取结果 JSON 里的 cases 列表（空则空列表）。"""
    cases = data.get("cases") if isinstance(data, dict) else []
    return cases if isinstance(cases, list) else []


def compare_records(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """对比新旧两份结果的 status / 提案字段 / 耗时 / 调用成本，返回差异行。"""
    old_map = {c.get("id"): c for c in _cases_of(old)}
    new_map = {c.get("id"): c for c in _cases_of(new)}
    diffs: list[str] = []
    ids = list(new_map) + [i for i in old_map if i not in new_map]
    for cid in ids:
        a = old_map.get(cid)
        b = new_map.get(cid)
        if a is None:
            diffs.append(f"[{cid}] 新增（旧基线无此文件）")
            continue
        if b is None:
            diffs.append(f"[{cid}] 缺失（新结果无此文件）")
            continue
        for key in ("status", "latency_ms"):
            if a.get(key) != b.get(key):
                diffs.append(f"[{cid}] {key}: {a.get(key)} -> {b.get(key)}")
        pa, pb = a.get("proposal") or {}, b.get("proposal") or {}
        for key in sorted(set(pa) | set(pb)):
            if pa.get(key) != pb.get(key):
                diffs.append(f"[{cid}] proposal.{key}: {pa.get(key)!r} -> {pb.get(key)!r}")
        ua, ub = a.get("usage") or {}, b.get("usage") or {}
        for key in ("calls", "cost_yuan"):
            if ua.get(key) != ub.get(key):
                diffs.append(f"[{cid}] usage.{key}: {ua.get(key)} -> {ub.get(key)}")
    return diffs


def build_report(
    records: list[dict[str, Any]],
    snapshot_before: dict[str, Any],
    snapshot_after: dict[str, Any],
) -> str:
    """生成人读 Markdown 报告：逐文件运行信息 + 完整 human_score + 汇总 + 备注 + 清理确认。"""

    def _fmt(v: Any) -> str:
        """表格单元格格式化：None 统一显示 —，布尔值显示 true/false。"""
        if v is None:
            return "—"
        if isinstance(v, bool):
            return "true" if v else "false"
        return str(v)

    status_counts: dict[str, int] = {}
    for r in records:
        st = str(r.get("status"))
        status_counts[st] = status_counts.get(st, 0) + 1
    status_summary = " / ".join(f"{k} {v}" for k, v in status_counts.items())

    lines = [
        "# 灌库评测基线报告（2026-12-29）",
        "",
        "## 逐文件运行结果",
        "",
        "| id | 文件 | 模式 | 状态 | 耗时(ms) | LLM调用 | 输入tokens | 输出tokens | 成本(元) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    scored_meta: list[int] = []
    rows_score: list[str] = []
    bad_notes: list[str] = []
    for r in records:
        usage = r.get("usage") or {}
        lines.append(
            f"| {r.get('id')} | {r.get('filename')} | {r.get('mode')} | {r.get('status')} "
            f"| {_fmt(r.get('latency_ms'))} | {_fmt(usage.get('calls'))} "
            f"| {_fmt(usage.get('prompt_tokens'))} | {_fmt(usage.get('completion_tokens'))} "
            f"| {_fmt(usage.get('cost_yuan'))} |"
        )
        hs = r.get("human_score") or {}
        meta = hs.get("metadata_score")
        if isinstance(meta, int):
            scored_meta.append(meta)
        rows_score.append(
            f"| {r.get('id')} | {_fmt(hs.get('should_ingest_correct'))} "
            f"| {_fmt(meta)} | {_fmt(hs.get('chunk_strategy_correct'))} "
            f"| {_fmt(hs.get('confidence_matches'))} | {_fmt(hs.get('security_ok'))} "
            f"| {_fmt(hs.get('dedup_ok'))} |"
        )
        notes = hs.get("notes") or ""
        if notes:
            bad_notes.append(f"- **{r.get('id')}**：{notes}")

    lines += [
        "",
        "> `—` = 该文件不适用或未评分（null）；字段名与规格 §4 评分表一致。",
        "",
        "## 人工评分（human_score）",
        "",
        "| id | should_ingest_correct | metadata_score(0-4) | chunk_strategy_correct | confidence_matches | security_ok | dedup_ok |",
        "|---|---|---:|---|---|---|---|",
        *rows_score,
        "",
        "## 汇总指标",
        "",
        f"- 文件数：{len(records)}",
        f"- 状态分布：{status_summary}",
        f"- 元数据均分：{sum(scored_meta) / len(scored_meta):.2f}" if scored_meta else "- 元数据均分：未评分",
        "",
        "## 坏案例与备注（notes）",
        "",
        *(bad_notes or ["- 无"]),
        "",
        "## 清理确认",
        "",
        f"- 跑前计数：`{json.dumps(snapshot_before, ensure_ascii=False)}`",
        f"- 跑后计数：`{json.dumps(snapshot_after, ensure_ascii=False)}`",
        f"- 是否回到基线：{'是' if snapshot_before == snapshot_after else '否（有残留，见上）'}",
        "",
    ]
    return "\n".join(lines)


# ── 第二层：真实执行（PG/MinIO/Milvus/LLM） ─────────────────────────────

def snapshot_counts() -> dict[str, int]:
    """数一遍四边当前数据量，用于跑前/跑后对比清理是否彻底。"""
    import db
    from pymilvus import MilvusClient
    from rag.config import Config
    from rag.storage.minio_client import MinioClient

    counts: dict[str, int] = {}
    conn = db._get_conn()
    try:
        with conn.cursor() as cur:
            for key, table in (("pg_documents", "documents"), ("agent_tasks", "agent_tasks")):
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                counts[key] = int(cur.fetchone()[0])
    finally:
        conn.close()

    client = MilvusClient(
        uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
        db_name=Config.MILVUS_DB_NAME,
    )
    for key, coll in (
        ("milvus_parent", Config.MILVUS_PARENT_COLLECTION),
        ("milvus_child", Config.MILVUS_CHILD_COLLECTION),
    ):
        rows = client.query(collection_name=coll, filter="", output_fields=["count(*)"])
        counts[key] = int(rows[0]["count(*)"] if rows else 0)

    minio = MinioClient()
    counts["minio_objects"] = sum(
        1 for _ in minio.client.list_objects(minio.bucket, recursive=True)
    )
    return counts


def cleanup_task(task_id: str) -> None:
    """删除某任务的所有 PG 痕迹：任务行、三张检查点表、成本记账行。"""
    import db

    conn = db._get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (task_id,))
            cur.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (task_id,))
            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (task_id,))
            cur.execute("DELETE FROM agent_tasks WHERE task_id = %s", (task_id,))
            cur.execute("DELETE FROM llm_usage WHERE session_id = %s", (task_id,))
        conn.commit()
    finally:
        conn.close()


def cleanup_document(object_key: str) -> None:
    """清理 full/dedup 模式写入的测试文档：BM25(内存) → MinIO+Milvus → PG documents。"""
    import db

    app_mod = sys.modules.get("app")
    rag_service = getattr(app_mod, "_rag_service", None) if app_mod else None
    if rag_service is not None:
        try:
            rag_service.bm25_index.remove_by_doc_ids([object_key])
        except Exception:
            print(f"[清理] BM25 移除失败（忽略）: {object_key}")

    from rag.indexer import DocumentIndexer

    indexer = DocumentIndexer()
    indexer.delete_document(object_key)
    indexer.vector_store.flush()     # Milvus 删除后 flush，保证紧接着计数时已生效
    db.delete_document_by_key(object_key)


def _delete_staging_safety(staging_key: str | None) -> None:
    """兜底删 MinIO 临时文件（正常 discard 已删；异常时防止残留）。"""
    if not staging_key:
        return
    try:
        from rag.storage.minio_client import MinioClient

        MinioClient().delete(staging_key)
    except Exception:
        print(f"[清理] staging 删除失败（忽略）: {staging_key}")


def _node_latencies(task: dict[str, Any]) -> dict[str, int]:
    """从任务 payload.progress 提取各节点耗时（毫秒）。"""
    progress = (task.get("payload") or {}).get("progress") or []
    return {p.get("node", "?"): int(p.get("latency_ms") or 0) for p in progress}


def run_case(item: dict[str, Any]) -> dict[str, Any]:
    """跑一个评测文件：上传 → 按 mode 走流程 → 采集 → 清理，异常也记录不抛出。"""
    from agent import task_store
    from agent.subgraphs.ingest import nodes as ingest_nodes

    cid = item["id"]
    record: dict[str, Any] = {
        "id": cid,
        "filename": item["filename"],
        "mode": item["mode"],
        "file_type": Path(item["filename"]).suffix.lower(),
        "file_size": 0,
        "status": None,
        "latency_ms": 0,
        "node_latencies": {},
        "analysis": {},
        "dedup": {},
        "dedup_seed": None,
        "proposal": None,
        "staging": None,
        "commit_result": None,
        "verify_result": None,
        "usage": None,
        "error": None,
    }
    task_id: str | None = None
    staging_key: str | None = None
    committed_key: str | None = None
    seed_task_id: str | None = None
    seed_staging_key: str | None = None
    t0 = time.monotonic()
    try:
        data = resolve_source(item).read_bytes()
        record["file_size"] = len(data)

        if item["mode"] in ("proposal", "full"):
            task = ingest_nodes.prepare_upload(data, item["filename"])
            task_id = task["task_id"]
            staging_key = (task.get("payload") or {}).get("staging_key")
            # 首次运行：停下时 status=waiting_confirm_1，propose 已产出提案
            ingest_nodes.run_ingest_graph(task_id)
            cur = task_store.get_task(task_id) or {}

            if item["mode"] == "proposal":
                record["status"] = cur.get("status")
                record["proposal"] = (cur.get("payload") or {}).get("proposal")
                record["dedup"] = (cur.get("payload") or {}).get("dedup") or {}
                record["analysis"] = (cur.get("payload") or {}).get("analysis") or {}
                if record["status"] == task_store.STATUS_WAITING_CONFIRM_1:
                    ingest_nodes.run_ingest_graph(task_id, resume_value={"decision": "discard"})
                    cur = task_store.get_task(task_id) or {}
                    record["status"] = cur.get("status")
            else:  # full：HITL#1 ok → apply → HITL#2 ok → commit → verify
                if cur.get("status") == task_store.STATUS_WAITING_CONFIRM_1:
                    record["proposal"] = (cur.get("payload") or {}).get("proposal")
                    record["dedup"] = (cur.get("payload") or {}).get("dedup") or {}
                    record["analysis"] = (cur.get("payload") or {}).get("analysis") or {}
                    ingest_nodes.run_ingest_graph(task_id, resume_value={"decision": "ok"})
                    cur = task_store.get_task(task_id) or {}
                    record["staging"] = (cur.get("payload") or {}).get("staging")
                    if cur.get("status") == task_store.STATUS_WAITING_CONFIRM_2:
                        ingest_nodes.run_ingest_graph(task_id, resume_value={"decision": "ok"})
                        cur = task_store.get_task(task_id) or {}
                payload = cur.get("payload") or {}
                record["commit_result"] = payload.get("commit_result")
                record["verify_result"] = payload.get("verify_result")
                record["status"] = cur.get("status")
                committed_key = (payload.get("commit_result") or {}).get("object_key") or task["object_key"]
        elif item["mode"] == "dedup":
            # 分两步：先拿种子文件走完整入库（产生带 content_hash 的台账），
            # 再拿同内容、不同文件名的副本上传，验证在 dedup 节点直接 skipped。
            seed_name = item.get("seed_filename") or item["filename"]
            seed_task = ingest_nodes.prepare_upload(data, seed_name)
            seed_task_id = seed_task["task_id"]
            seed_staging_key = (seed_task.get("payload") or {}).get("staging_key")
            ingest_nodes.run_ingest_graph(seed_task_id)
            seed_cur = task_store.get_task(seed_task_id) or {}
            if seed_cur.get("status") == task_store.STATUS_WAITING_CONFIRM_1:
                ingest_nodes.run_ingest_graph(seed_task_id, resume_value={"decision": "ok"})
                seed_cur = task_store.get_task(seed_task_id) or {}
            if seed_cur.get("status") == task_store.STATUS_WAITING_CONFIRM_2:
                ingest_nodes.run_ingest_graph(seed_task_id, resume_value={"decision": "ok"})
                seed_cur = task_store.get_task(seed_task_id) or {}
            seed_payload = seed_cur.get("payload") or {}
            committed_key = (seed_payload.get("commit_result") or {}).get("object_key") or seed_task["object_key"]
            record["dedup_seed"] = {
                "filename": seed_name,
                "status": seed_cur.get("status"),
                "verify_ok": (seed_payload.get("verify_result") or {}).get("ok"),
                "usage": summarize_usage(seed_task_id),
            }

            task = ingest_nodes.prepare_upload(data, item["filename"])
            task_id = task["task_id"]
            staging_key = (task.get("payload") or {}).get("staging_key")
            ingest_nodes.run_ingest_graph(task_id)
            cur = task_store.get_task(task_id) or {}
            payload = cur.get("payload") or {}
            record["status"] = cur.get("status")
            record["dedup"] = payload.get("dedup") or {}
            record["analysis"] = payload.get("analysis") or {}
        else:
            raise ValueError(f"未知 mode: {item['mode']}")

        record["error"] = cur.get("error")
        record["node_latencies"] = _node_latencies(cur)
        record["usage"] = summarize_usage(task_id)
    except Exception as exc:
        record["error"] = str(exc)
        if task_id is not None:
            try:
                cur = task_store.get_task(task_id) or {}
                record["status"] = record["status"] or cur.get("status")
                record["node_latencies"] = _node_latencies(cur)
                record["usage"] = summarize_usage(task_id)
            except Exception:
                pass
    finally:
        record["latency_ms"] = int((time.monotonic() - t0) * 1000)
        if committed_key:
            try:
                cleanup_document(committed_key)
            except Exception as exc:
                record["error"] = (record["error"] or "") + f" | cleanup_document 失败: {exc}"
        if task_id is not None:
            _delete_staging_safety(staging_key)
            try:
                cleanup_task(task_id)
            except Exception as exc:
                record["error"] = (record["error"] or "") + f" | cleanup_task 失败: {exc}"
        if seed_task_id is not None:
            _delete_staging_safety(seed_staging_key)
            try:
                cleanup_task(seed_task_id)
            except Exception as exc:
                record["error"] = (record["error"] or "") + f" | cleanup_task(seed) 失败: {exc}"
    return record


def _merge_human_scores(records: list[dict[str, Any]], old_path: Path) -> None:
    """保留旧基线里的 human_score，避免重跑时把人工评分覆盖掉。"""
    if not old_path.is_file():
        return
    try:
        old = json.loads(old_path.read_text(encoding="utf-8"))
        old_map = {c.get("id"): c for c in _cases_of(old)}
        for r in records:
            prev = old_map.get(r["id"]) or {}
            if prev.get("human_score"):
                r["human_score"] = prev["human_score"]
    except Exception:
        print(f"[警告] 读取旧基线 human_score 失败（忽略）: {old_path}")


def main(argv: list[str] | None = None) -> int:
    """脚本入口：--report 只重生成报告；否则跑评测并写结果/基线。"""
    parser = argparse.ArgumentParser(description="灌库评测脚本")
    parser.add_argument("--only", help="只跑指定 id，逗号分隔")
    parser.add_argument("--baseline", action="store_true", help="同时写 baseline_20261229.json")
    parser.add_argument("--compare", help="与旧基线 JSON 对比并打印差异")
    parser.add_argument("--report", action="store_true", help="从 baseline JSON 重生成 Markdown 报告")
    parser.add_argument("--internal-single", help="内部参数：只跑单个 id（每个文件独立子进程隔离内存）")
    parser.add_argument("--out", help="内部参数：单个结果写入路径")
    args = parser.parse_args(argv)

    if args.report:
        data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        md = build_report(data.get("cases", []), data.get("snapshot_before", {}), data.get("snapshot_after", {}))
        BASELINE_MD.write_text(md, encoding="utf-8")
        print(f"[报告] 已写入 {BASELINE_MD}")
        return 0

    if args.internal_single:
        # 评测进程不需要本地模型推理（Embedding 走 API、Rerank 默认关）：
        # 预先屏蔽可选大依赖，避免 langchain_openai / langchain_text_splitters
        # 顺手 import transformers+torch（约 700MB），与 PDF 解析叠加触发 OOM。
        sys.modules.setdefault("transformers", None)
        sys.modules.setdefault("sentence_transformers", None)
        item = select_items(load_manifest(), args.internal_single)[0]
        if item["mode"] == "full":
            # full 模式需要进程内初始化 RagService，commit 才能更新 BM25 并在 verify 里核对
            import app as app_module

            app_module.get_rag_service()
        record = run_case(item)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    items = select_items(load_manifest(), args.only)
    print(f"[清单] 校验通过，待评测 {len(items)} 个文件: {[i['id'] for i in items]}")

    before = snapshot_counts()
    print(f"[基线] 跑前计数: {before}")

    records: list[dict[str, Any]] = []
    for item in items:
        print(f"[跑] {item['id']} ({item['filename']}, mode={item['mode']}) …", flush=True)
        # 每个文件放独立子进程：解析 PDF + 后续入库的内存峰值不叠加，避免 3.5GB 机器 OOM
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_path = Path(tmp.name)
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--internal-single", item["id"], "--out", str(out_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            if proc.returncode == 0 and out_path.is_file():
                rec = json.loads(out_path.read_text(encoding="utf-8"))
            else:
                rec = {
                    "id": item["id"], "filename": item["filename"], "mode": item["mode"],
                    "status": None, "latency_ms": 0, "usage": None,
                    "error": f"子进程退出码 {proc.returncode}: {(proc.stderr or proc.stdout)[-500:]}",
                }
        except subprocess.TimeoutExpired:
            rec = {"id": item["id"], "filename": item["filename"], "mode": item["mode"],
                   "status": None, "latency_ms": 0, "usage": None, "error": "子进程超时(420s)"}
        finally:
            out_path.unlink(missing_ok=True)
        records.append(rec)
        print(f"     -> status={rec.get('status')} latency={rec.get('latency_ms')}ms "
              f"calls={(rec.get('usage') or {}).get('calls')} error={rec.get('error')}", flush=True)

    after = snapshot_counts()
    print(f"[基线] 跑后计数: {after}")
    cleanup_ok = before == after
    print(f"[清理] {'已回到基线' if cleanup_ok else '未回到基线（有残留）'}")

    run_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "run_at": run_at,
        "cases": records,
        "snapshot_before": before,
        "snapshot_after": after,
        "cleanup_ok": cleanup_ok,
    }
    run_path = EVAL_DIR / f"run_{run_at}.json"
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[输出] 原始结果: {run_path}")

    if args.baseline:
        _merge_human_scores(records, BASELINE_JSON)
        BASELINE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        BASELINE_MD.write_text(build_report(records, before, after), encoding="utf-8")
        print(f"[输出] 基线 JSON: {BASELINE_JSON}")
        print(f"[输出] 基线报告: {BASELINE_MD}")

    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diffs = compare_records(old, result)
        print("[对比] 无差异" if not diffs else "[对比] 差异:\n" + "\n".join(diffs))

    return 0 if cleanup_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
