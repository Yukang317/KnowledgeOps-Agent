"""PG 台账父子块数对账脚本（阶段 8.1 待办 #18 步骤 5 / #27）。

一句话：对比 PG documents 台账记的 parent_count / child_count
与 Milvus 父子集合里实际存在的向量行数，把不一致的台账修正回来。

## 背景（为什么会有不一致）

- PG documents 是「台账」，只记上次入库 / 上次重建后写进去的块数；
- Milvus 是「实际向量」，2026-12-20 改标题切块后重建得到 301 父 / 1339 子；
- 旧的 PG 台账还停在 7 月纯文本切法的 322 父 / 1553 子。

rebuild_index.py 以后每次成功重建会直接回写台账；本脚本负责
「历史遗留的那次不一致」和以后随时可跑的核对。

## 数据流

    PG documents（object_key / filename / parent_count / child_count）
      + Milvus parent_chunks / child_chunks 按 doc_path_name 实时计数
      → 逐篇对比：不一致 / PG 有但 Milvus 无 / Milvus 有但 PG 无
      → --dry-run 只打印；正式模式把不一致的篇目 UPDATE 回 PG
      → 写后重新对比，输出对账后是否 0 篇不一致

## 用法

    uv run python scripts/reconcile_ledger.py --dry-run
    uv run python scripts/reconcile_ledger.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# 项目根目录（personal_assistant/）；直接 `uv run scripts/xxx.py` 时手动补搜索路径
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pymilvus import MilvusClient

from db import list_documents, update_document_chunk_counts
from rag.config import Config

logger = logging.getLogger(__name__)


def fetch_milvus_counts() -> dict[str, dict[str, int]]:
    """实时统计 Milvus 中每篇文档的父块 / 子块数量。

    用 query_iterator 分批取轻量字段 doc_path_name（不取 content_vector），
    按文档路径累加计数；这样得到的是「当前实际可查到的行数」，
    不受 Milvus 已删除但未物理清理的统计残留影响。

    Returns:
        {object_key: {"parent_count": int, "child_count": int}}
        此刻值例：{"documents/2026/07/docs/阶段7技术方案.md": {"parent_count": 4, "child_count": 16}, ...}
    """
    client = MilvusClient(
        uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
        db_name=Config.MILVUS_DB_NAME,
    )
    counts: dict[str, dict[str, int]] = {}

    # 两个集合分别数：父集合数出来写入 parent_count，子集合数出来写入 child_count
    collection_fields = (
        (Config.MILVUS_PARENT_COLLECTION, "parent_count"),
        (Config.MILVUS_CHILD_COLLECTION, "child_count"),
    )
    for collection_name, count_key in collection_fields:
        it = client.query_iterator(
            collection_name=collection_name,
            filter="",
            output_fields=["doc_path_name"],
            batch_size=500,
        )
        try:
            while True:
                batch = it.next()
                if not batch:
                    break
                for row in batch:
                    # 此刻值例：row={"doc_path_name": "documents/2026/07/docs/阶段7技术方案.md"}
                    key = row["doc_path_name"]
                    counts.setdefault(key, {"parent_count": 0, "child_count": 0})[count_key] += 1
        finally:
            it.close()
    return counts


def diff_counts(
    ledger: dict[str, dict[str, Any]],
    actual: dict[str, dict[str, int]],
) -> dict[str, list[dict[str, Any]]]:
    """对比 PG 台账与 Milvus 实际计数。

    Args:
        ledger: {object_key: {"filename": ..., "parent_count": ..., "child_count": ...}}
        actual: fetch_milvus_counts() 的返回值。

    Returns:
        {
          "mismatches": [{"object_key", "filename", "ledger_parent", "ledger_child", "actual_parent", "actual_child"}],
          "missing_in_milvus": [object_key, ...],   # PG 有记录但 Milvus 0 行
          "orphan_in_milvus": [object_key, ...],    # Milvus 有向量但 PG 没台账
        }
    """
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []

    for key, row in ledger.items():
        if key not in actual:
            # Milvus 里一行都没有：不能武断把台账改成 0，单独报告人工确认
            missing.append(key)
            continue
        act = actual[key]
        # PG 台账上的数 vs Milvus 实际数，任一不同都算不一致
        if row["parent_count"] != act["parent_count"] or row["child_count"] != act["child_count"]:
            mismatches.append(
                {
                    "object_key": key,
                    "filename": row["filename"],
                    "ledger_parent": row["parent_count"],
                    "ledger_child": row["child_count"],
                    "actual_parent": act["parent_count"],
                    "actual_child": act["child_count"],
                }
            )

    orphans = [key for key in actual if key not in ledger]
    return {
        "mismatches": mismatches,
        "missing_in_milvus": missing,
        "orphan_in_milvus": orphans,
    }


def _load_ledger() -> dict[str, dict[str, Any]]:
    """读 PG documents 台账，整理成 {object_key: 行信息} 便于与 Milvus 对比。"""
    return {
        d["object_key"]: {
            "filename": d["filename"],
            "parent_count": d["parent_count"],
            "child_count": d["child_count"],
        }
        for d in list_documents()
    }


def _print_report(title: str, ledger: dict[str, dict[str, Any]], actual: dict[str, dict[str, int]], diff: dict[str, list]) -> None:
    """打印对账摘要和每篇不一致的明细。"""
    pg_p = sum(v["parent_count"] for v in ledger.values())
    pg_c = sum(v["child_count"] for v in ledger.values())
    mv_p = sum(v["parent_count"] for v in actual.values())
    mv_c = sum(v["child_count"] for v in actual.values())
    print(f"\n[{title}] PG {len(ledger)} 篇（{pg_p} 父 / {pg_c} 子）| Milvus {len(actual)} 篇（{mv_p} 父 / {mv_c} 子）")
    print(
        f"不一致 {len(diff['mismatches'])} 篇，"
        f"PG 有但 Milvus 无 {len(diff['missing_in_milvus'])} 篇，"
        f"Milvus 有但 PG 无 {len(diff['orphan_in_milvus'])} 篇"
    )
    for m in diff["mismatches"]:
        print(
            f"  {m['filename']}: PG {m['ledger_parent']}/{m['ledger_child']} "
            f"-> Milvus {m['actual_parent']}/{m['actual_child']}"
        )
    for key in diff["missing_in_milvus"]:
        print(f"  PG 有但 Milvus 无：{key}")
    for key in diff["orphan_in_milvus"]:
        print(f"  Milvus 有但 PG 无：{key}")


def main() -> int:
    """命令行入口：对账 → 打印差异 → 非 dry-run 时回写 PG → 再次对账验证。"""
    parser = argparse.ArgumentParser(description="PG 台账父子块数与 Milvus 实际对账")
    parser.add_argument("--dry-run", action="store_true", help="只打印差异，不写 PG")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ledger = _load_ledger()
    actual = fetch_milvus_counts()
    diff = diff_counts(ledger, actual)
    _print_report("对账前", ledger, actual, diff)

    if args.dry_run:
        print("\n[dry-run] 未写 PG。")
        return 0

    # 只回写「两边都有但数字不一致」的篇目；缺失/孤儿的只报告不擅自改
    updated = 0
    errors: list[str] = []
    for m in diff["mismatches"]:
        try:
            affected = update_document_chunk_counts(
                m["object_key"], m["actual_parent"], m["actual_child"]
            )
            if affected != 1:
                raise RuntimeError(f"受影响行数为 {affected}")
            updated += 1
        except Exception as exc:
            logger.error("回写失败 %s: %s", m["object_key"], exc)
            errors.append(f"{m['object_key']}: {exc}")

    # 写后重新读一遍 PG + Milvus 再比对，确认结果
    ledger_after = _load_ledger()
    actual_after = fetch_milvus_counts()
    diff_after = diff_counts(ledger_after, actual_after)
    print(f"\n已回写 {updated} 篇，失败 {len(errors)} 篇")
    for e in errors:
        print(f"  回写失败：{e}")
    _print_report("对账后", ledger_after, actual_after, diff_after)

    ok = (
        not errors
        and not diff_after["mismatches"]
        and not diff_after["missing_in_milvus"]
        and not diff_after["orphan_in_milvus"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
