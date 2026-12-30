"""回填历史文档的 content_hash（阶段 8.1 待办 #18 步骤 3）。

一句话：给旧 67 篇 content_hash 为空串的文档补上「解析后纯文本的 SHA-256」。

## 数据流

    PostgreSQL documents（筛 content_hash = '' 的旧行）
      → 逐个 object_key 从 MinIO 下载原始文件字节
      → DocumentParserCoordinator.parse(file_data, file_type) 解析成纯文本
      → compute_content_hash(text) 算 SHA-256（与 analyze_node 同一套规则）
      → dry-run：只检查解析失败 / 重复 hash，不写库
      → 正式：UPDATE documents SET content_hash=%s
              WHERE object_key=%s AND content_hash=''（只填空值，可重复执行）

## 为什么是独立脚本而不是走灌库主流程

灌库主流程（agent/subgraphs/ingest）会重新切块、写 Milvus、调 LLM 生成提案并走两次人工确认。
本次只需要补 PG 的 content_hash 一列，不能动 Milvus 向量和 MinIO 原文件，
所以做成 scripts/ 下的维护脚本，复用主流程里的解析和哈希函数。

## 用法

    # 只算不写，看覆盖数 / 重复 hash / 解析失败
    uv run python scripts/backfill_content_hash.py --dry-run

    # 正式回填（拒绝在有重复或解析失败时写入）
    uv run python scripts/backfill_content_hash.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# 项目根目录（personal_assistant/）：直接 `uv run scripts/xxx.py` 时
# Python 只会把 scripts/ 加进搜索路径，找不到 db / rag，所以手动补上项目根
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.subgraphs.ingest.state import compute_content_hash
from db import _get_conn, list_documents
from rag.parser.coordinator import DocumentParserCoordinator
from rag.storage.minio_client import MinioClient

logger = logging.getLogger(__name__)


def compute_doc_hash(doc: dict[str, Any], minio: MinioClient, parser: DocumentParserCoordinator) -> str:
    """计算单篇文档的 content_hash。

    输入:
        doc: PG documents 的一行 dict（list_documents 返回），至少含 object_key / file_type。
        minio: MinIO 客户端，用于下载原始字节。
        parser: 文档解析协调器，与灌库主流程 analyze_node 用的是同一个类。
    输出:
        64 位小写十六进制 SHA-256 字符串（与 analyze_node 对同一份文件算出的值一致）。
    副作用:
        只读 MinIO，不写任何存储。
    """
    # 此刻值例：object_key="documents/2026/07/docs/阶段7技术方案.md"
    file_data = minio.download(doc["object_key"])
    # 语法：按 file_type（如 ".md" / ".txt"）选对应解析器，返回纯文本全文
    text = parser.parse(file_data, doc["file_type"])
    if not text or not text.strip():
        # 解析不出文本时不能把空串哈希写进库，交上层记录失败并拒绝回填
        raise ValueError("解析后内容为空")
    # 与 analyze_node（nodes.py:604）调用同一个函数，保证新旧文档口径一致
    return compute_content_hash(text)


def find_duplicate_groups(items: list[dict[str, str]]) -> dict[str, list[str]]:
    """找出 content_hash 相同的文档组。

    为什么需要：documents.content_hash 上有部分唯一索引
    （db.py:97-99，只约束非空值），如果两篇历史文档解析后内容完全相同，
    两行都回填同一个非空 hash 时第二条 UPDATE 会被唯一索引拒绝。

    Args:
        items: [{"object_key": ..., "content_hash": ...}, ...]。

    Returns:
        {hash: [object_key, ...]}，只包含出现次数 > 1 的组；无重复返回 {}。
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for it in items:
        # 按 64 位 hash 分组，值为拥有该 hash 的 object_key 列表
        groups[it["content_hash"]].append(it["object_key"])
    # 过滤掉只有 1 篇的组，剩下的就是冲突组
    return {h: keys for h, keys in groups.items() if len(keys) > 1}


def update_empty_content_hash(conn: Any, object_key: str, content_hash: str) -> int:
    """把指定文档的 content_hash 从空串更新为算出的 hash。

    SQL 里带 AND content_hash = '' 是为了幂等：重复执行脚本时，
    已经回填过的行不会再次被改，也不会覆盖新流程刚写入的值。

    Returns:
        受影响行数：1 表示更新成功，0 表示没找到该 object_key 或它已有非空 hash。
    """
    with conn.cursor() as cur:
        # 语法：%s 是 psycopg2 参数占位符，实际值由第二个参数元组绑定
        # 此刻值：content_hash="b56d9d..."（64 位），object_key="documents/2026/07/docs/阶段7技术方案.md"
        cur.execute(
            """
            UPDATE documents
            SET content_hash = %s
            WHERE object_key = %s
              AND content_hash = ''
            """,
            (content_hash, object_key),
        )
        return cur.rowcount


def main() -> int:
    """命令行入口：计算 hash → 检查重复/失败 → 写入或 dry-run。

    退出码：0 = 成功（或没有需要回填的文档）；1 = 有解析失败/重复 hash/写入异常。
    """
    parser_args = argparse.ArgumentParser(description="回填历史文档 content_hash")
    parser_args.add_argument("--dry-run", action="store_true", help="只计算和检查，不写 PG")
    args = parser_args.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 只处理 content_hash 为空串的历史行；已回填的行跳过（支持重复运行）
    docs = [d for d in list_documents() if not (d.get("content_hash") or "").strip()]
    if not docs:
        print("没有 content_hash 为空的文档，无需回填。")
        return 0

    minio = MinioClient()
    parser = DocumentParserCoordinator()
    items: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []

    # 第一遍只读计算全部 hash，不碰 PG；任何一篇失败先记下来，不中途写库
    for i, doc in enumerate(docs, 1):
        try:
            content_hash = compute_doc_hash(doc, minio, parser)
        except Exception as exc:
            # 例：解析后内容为空 → {"object_key": "...", "error": "解析后内容为空"}
            logger.error("计算失败 %s: %s", doc["object_key"], exc)
            failures.append({"object_key": doc["object_key"], "error": str(exc)})
            continue
        items.append({"object_key": doc["object_key"], "content_hash": content_hash})
        # flush=True：67 篇也要逐行实时显示进度，避免误以为卡死
        print(f" [{i}/{len(docs)}] {doc['filename']} -> {content_hash[:12]}...", flush=True)

    duplicates = find_duplicate_groups(items)
    print(f"\n共 {len(docs)} 篇：算出 {len(items)} 篇，失败 {len(failures)} 篇，重复组 {len(duplicates)} 组")

    # 有失败或重复都拒绝写入：保证所有行要么都回填，要么都不动
    for f in failures:
        print(f"  失败：{f['object_key']}  {f['error']}")
    for h, keys in duplicates.items():
        print(f"  重复 hash {h[:12]}...：{keys}")
    if failures or duplicates:
        print("存在失败或重复 hash，未写入任何数据。")
        return 1

    if args.dry_run:
        print(f"[dry-run] 可回填 {len(items)} 篇，未写 PG。")
        return 0

    # 正式写入：同一个连接内逐篇 UPDATE，失败则整体回滚，避免只写一半
    conn = _get_conn()
    try:
        for it in items:
            affected = update_empty_content_hash(conn, it["object_key"], it["content_hash"])
            if affected != 1:
                # 可能被并发回填、或刚才被删除：中止并回滚已改的行
                raise RuntimeError(f"更新 {it['object_key']} 受影响行数为 {affected}")
        conn.commit()
    except Exception as exc:
        conn.rollback()
        logger.error("回填失败，已回滚：%s", exc)
        return 1
    finally:
        conn.close()

    # 写完立刻回查：确认只剩 0 篇空值
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents WHERE content_hash = ''")
            empty_left = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM documents WHERE content_hash <> ''")
            filled = cur.fetchone()[0]
    finally:
        conn.close()
    print(f"已回填 {len(items)} 篇；当前非空 {filled} 篇，仍为空 {empty_left} 篇。")
    return 0 if empty_left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
