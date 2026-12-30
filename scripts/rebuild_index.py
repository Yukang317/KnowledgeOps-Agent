"""
向量库全量重建 — 阶段 8.0c

一句话：把 Milvus 里的向量全部推倒，从 MinIO 的原始文件重新算一遍。

## 为什么需要这个脚本

这是整个数据安全方案的基石。三个存储系统的地位并不平等：

    MinIO       原始文件        ← 真正的「源数据」，丢了就真丢了，必须备份
    PostgreSQL  台账 + 对话      ← 源数据，必须备份（pg_dump）
    Milvus      向量索引        ← **派生数据**，可以从上面两个重新算出来

想清楚这一点之后，备份策略一下子就简单了：**Milvus 根本不需要备份**。
它占的空间最大、备份最麻烦，但只要 MinIO 和 PG 还在，跑一遍这个脚本
就能重建出来。这是个很值得在面试里讲的取舍。

## 一份代码，三种用途

1. **灾备恢复**：Milvus 数据损坏 / 误删 collection → 重建
2. **换模型**：embedding 模型从 API 模式换成本地 BGE，或者换成别的模型，
   向量维度和语义空间都变了，旧向量全部作废 → 重建
3. **迁移演练**：阶段 8.6 要把整套系统从 ECS 搬到本地电脑。
   搬家流程就是「OSS 恢复 → 跑这个脚本 → 验证」。
   所以 8.0c 的恢复演练 = 8.6 的迁移演练，做一次等于练两次。

参考项目 mildoc 里把这个叫 full-refresh 模式，阶段 8.1 的灌库 Agent
会把它作为三种触发源之一（手动上传 / backfill 补漏 / full-refresh 全量）。

## 数据流

    PostgreSQL documents 表（台账：有哪些文档、object_key 是什么）
      → 逐个 object_key 从 MinIO 下载原始文件字节
      → DocumentIndexer.index_document() 走完整管线
        （解析 → 语义分块 → 父子块 → 向量化 → 写 Milvus）
      → 统计成功/失败，失败的单独列出来

注意方向：**PG 驱动，MinIO 供料，Milvus 接收**。
不能反过来从 Milvus 读列表——它正是要被清空的那个。

## 用法

    # 先看看会重建哪些，不真跑
    uv run scripts/rebuild_index.py --dry-run

    # 真的重建（会二次确认）
    uv run scripts/rebuild_index.py

    # 只重建某一个文档（调试用）
    uv run scripts/rebuild_index.py --only "documents/2026/09/学习笔记.md"
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

# 项目根目录（personal_assistant/）；直接 `uv run scripts/rebuild_index.py` 时，
# Python 只会把 scripts/ 加进搜索路径，找不到 db / rag，所以手动补上项目根
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from db import list_documents, update_document_chunk_counts
from rag.indexer import DocumentIndexer
from rag.storage.minio_client import MinioClient
from rag.storage.vector_store import MilvusVectorStore

logger = logging.getLogger(__name__)


def list_source_documents(only: str | None = None) -> list[dict[str, Any]]:
    """从 PostgreSQL 的 documents 台账读出所有待重建文档。

    为什么是从 PG 读而不是从 MinIO 列举：
    `MinioClient` 目前只有 upload / download / delete / exists 四个方法，
    没有 list（见 rag/storage/minio_client.py）。而且就算有，MinIO 里
    可能存着台账之外的垃圾文件，PG 的 documents 表才是权威的「有哪些文档」。

    Args:
        only: 只要某一个 object_key；None 表示全部。用于调试单个文档。

    Returns:
        list[dict]: db.list_documents() 的返回值，每项含
            id / filename / file_type / object_key / file_md5 / ... 字段。
            only 指定但没找到时返回空列表。
    """
    # 复用 db.py:316 的现成台账查询；返回每条含 object_key / filename 等字段
    docs = list_documents()

    # 此刻值：--only "documents/2026/09/学习笔记.md" 时只留匹配那一条
    # 为什么：调试单个文档时不用全量重建，避免误伤其他文档
    if only:
        docs = [d for d in docs if d["object_key"] == only]
        if not docs:
            # 调用方看到空列表时能知道是「没找到」而不是「台账为空」
            logger.warning("台账里没有 object_key = %s 的文档", only)

    return docs


def confirm_destructive(count: int, assume_yes: bool) -> bool:
    """重建前的二次确认。

    这个脚本会**删掉 Milvus 里的全部向量**。如果 MinIO 恰好也出了问题
    （比如 bucket 被误删），删完就再也重建不出来了，是不可逆的数据丢失。
    所以必须在删之前让人看一眼、敲一次确认。

    自动化场景（cron 定时任务）用 --yes 跳过，但默认必须拦一道。

    Args:
        count: 即将重建的文档数量，显示给用户看。
        assume_yes: 命令行传了 --yes 就直接放行。

    Returns:
        bool: True 表示继续，False 表示用户取消。
    """
    # --yes 时跳过交互，给 cron 用
    # 为什么：自动任务里没人能敲键盘，不跳过就会卡死
    if assume_yes:
        return True

    # 此刻值：count=66 时显示「即将清空 Milvus 向量库，并重建 66 个文档的索引」
    # 为什么：把不可逆后果说清楚，给人两秒钟反应时间
    print(f"\n⚠️  即将清空 Milvus 向量库，并重建 {count} 个文档的索引。")
    print("    重建期间检索功能不可用。")
    print("    若 MinIO 同时异常，数据将无法恢复。")

    # 要求完整打 yes 而不是 y，防止手滑确认；大小写和空格都容错
    answer = input('    确认请输入 "yes"：').strip().lower()

    # 此刻值："yes" → True；"y" / "no" / 空串 → False
    # 调用方靠这个布尔值决定是继续还是打印「已取消」并返回退出码 2
    return answer == "yes"


def reset_collections(store: MilvusVectorStore) -> None:
    """清空 Milvus 的父子两个集合。

    项目里 `MilvusVectorStore` 没有「drop collection」方法，只有
    `delete_by_doc_path(doc_path_name)`（vector_store.py:474）按文档删。
    所以这里用「遍历台账逐个删」的方式达到清空效果，而不是 drop 整个集合。

    这样做其实更安全：drop collection 会连 schema 和索引配置一起删掉，
    重建时要重新创建索引（IVF_FLAT + IP，nlist=1024），中间任何一步
    参数敲错都会让检索效果悄悄劣化。逐个删只动数据，schema 原封不动。

    Args:
        store: Milvus 向量存储实例。

    Raises:
        ConnectionError: Milvus 不可达时。
    """
    # TODO(human): 遍历 list_source_documents() 的每个 object_key，
    #              调 store.delete_by_doc_path(object_key)，最后 store.flush()
    # PG 台账里的全部文档
    docs = list_source_documents()
    for doc in docs:
        # 复用已有的按文档删除方法，vector_store.delete_by_doc_path(路径)，删该文档的父子集合里的向量块
        store.delete_by_doc_path(doc["object_key"])     # ===仅发指令===
    
    # 把 父子集合里所有还没落盘的改动（新增+删除的指令）整理写进磁盘，即刷盘（把暂存的改动写进磁盘）
    store.flush()
    logger.info("已经清空 %d 个文档的向量", len(docs))


def rebuild_one(
    indexer: DocumentIndexer,
    minio: MinioClient,
    doc: dict[str, Any],
) -> dict[str, Any]:
    """重建单个文档的索引。

    从 MinIO 拿回原始文件字节，再喂给 `DocumentIndexer.index_document()`
    走一遍完整管线。注意 index_document 内部有 MD5 去重逻辑
    （rag/indexer.py:202），因为前面 reset_collections 已经把向量删干净了，
    `check_document_exists` 会返回 False，所以会当成新文档正常索引。

    **这个函数必须自己吞掉异常**。重建 50 个文档时第 12 个坏了，
    不能让整个脚本崩掉——那样前 11 个白跑，后 38 个也没机会跑。
    正确做法是记下这一个失败，继续跑剩下的，最后统一汇报。
    这正是参考项目 mildoc 的反面教材之一：部分失败仍算整体成功。

    Args:
        indexer: 文档索引器实例（复用，别在循环里反复 new，
            它的构造函数会连 Milvus、连 MinIO、加载 embedding 模型）。
        minio: MinIO 客户端。
        doc: 台账里的一条记录，至少要有 object_key 和 filename。

    Returns:
        dict: {"object_key": ..., "ok": True/False,
               "parent_count": int, "child_count": int, "error": str | None}
    """
    # TODO(human): try 里 minio.download(object_key) 拿字节，
    #              再 indexer.index_document(file_data, filename)，组装成功结果；
    #              except 里 logger.error 后返回 ok=False 和错误字符串
    # 此刻值例：object_key="documents/2026/12/笔记.md"、filename="笔记.md"
    object_key = doc["object_key"]
    filename = doc["filename"]

    try:
        # 返回文件原始字节，例：file_data = b"%PDF-1.4..." 或 Markdown 的 UTF-8 字节
        file_data = minio.download(object_key)
        # 语法：关键字参数 object_key 原样透传台账里的路径
        # 此刻值：object_key="documents/2026/07/docs/阶段7技术方案.md"（取自 PG 台账）
        # 为什么：不传的话 index_document 会按当天日期重算成 documents/2026/12/...，
        #         重建出来的向量路径与 PG 台账/引用对不上
        # 走完整索引管线：解析-分块-向量化-写Milvus，值例：{"parent_count": 8, "child_count": 35, ...}
        result = indexer.index_document(file_data, filename, object_key=object_key)

        # 这个函数的返回值会被 rebuild_all 汇总；ok=True 表示这篇成功
        return {
            "object_key": object_key,
            "ok": True,
            "parent_count": result.get("parent_count", 0),
            "child_count": result.get("child_count", 0),
            "error": None,
        }
    except Exception as exc:
        # 例：exc = RuntimeError("embedding timeout") → error="embedding timeout"
        logger.error("重建失败 %s: %s", object_key, exc)
        return {
            "object_key": object_key,
            "ok": False,
            "parent_count": 0,
            "child_count": 0,
            "error": str(exc),
        }





def rebuild_all(
    docs: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """重建主流程：清空 → 逐个重建 → 汇总。

    进度打印是刻意保留的。重建 50 个文档可能跑十几分钟，
    中间一点输出都没有的话，人会以为卡死了然后 Ctrl+C —— 那才是真的坏事
    （删了一半、建了一半，处于最糟糕的中间状态）。

    Args:
        docs: 待重建的文档台账列表。
        dry_run: 只打印计划，不真的动 Milvus。

    Returns:
        dict: {"total": int, "succeeded": int, "failed": int,
               "elapsed_sec": float, "failures": [失败的 dict 列表]}
    """
    # TODO(human): dry_run 则打印列表后直接返回统计；
    #              否则 new 出 indexer/minio/store，先 reset_collections，
    #              再循环 rebuild_one 并打印「[i/total] 文件名 → 结果」，
    #              最后汇总成功失败数和耗时
    # 文档总数；开始时刻（秒）
    total = len(docs)
    started = time.time()   # 例：1766602805.12

    if dry_run:
        # dry-run 只把「会重建哪些文档」打出来，不连 Milvus/MinIO，也不删任何数据
        print(f"\n[dry_run] 将重建 {total} 个文档：")
        for i, doc in enumerate(docs, 1):
            # flush=True：每行立刻刷出到终端；`| tee` 时 stdout 默认按块缓冲，不刷会憋到结束才显示
            print(f" [{i}/{total}] {doc['filename']}  ({doc['object_key']})", flush=True)
        # 返回统一结构的汇总；succeeded=0 表示还没开始真正建文档
        return {
            "total": total,
            "succeeded": 0,
            "failed": 0,
            "elapsed_sec": 0.0,
            "failures": [],
            "ledger_failed": 0,
            "ledger_failures": [],
        }
    
    # 语法：创建实例；这两行会很重（连 Milvus、连 MinIO、初始化 embedding），必须在循环外只做一次
    indexer = DocumentIndexer()       # 内部已建好 vector_store 和 minio 连接
    minio=MinioClient()

    # 复用 indexer 已经建好的 Milvus 连接。清空Milvus并重建集合
    reset_collections(indexer.vector_store)

    results = []
    for i, doc in enumerate(docs, 1):
        # 每个文档单独try和重建。 r 是rebuild_one() 返回的字典
        r = rebuild_one(indexer, minio, doc)
        mark = "OK" if r["ok"] else "FAIL"
        # 成功时打印这篇的父子块数（此刻值例：父块 8 / 子块 35），便于与 PG 台账对账；
        # 失败时打印错误原因，方便直接复制去排查
        detail = (
            f" 父块={r['parent_count']} 子块={r['child_count']}"
            if r["ok"]
            else f" {r['error']}"
        )
        # 输出进度，防止用户认为卡死按 ctrl + c，那样会停在「删完了只建一半」的最糟状态
        # flush=True：配合 `| tee` 时让每篇结果实时落盘，而不是等进程结束才一次性刷出
        print(f" [{i}/{total}] {doc['filename']} -> {mark}{detail}", flush=True)
        # 重建成功后把实际父子块数回写 PG 台账，避免台账停留在 7 月旧切法的数字；
        # 回写失败只单独记账（ledger_failures），不改变这篇向量已重建成功的事实
        if r["ok"]:
            try:
                # 方法在 db.py
                affected = update_document_chunk_counts(
                    r["object_key"], r["parent_count"], r["child_count"]
                )
                if affected != 1:
                    # 0 表示台账里找不到这个 object_key，需要人工核查
                    raise RuntimeError(f"PG 台账受影响行数为 {affected}")
            except Exception as exc:
                logger.error("回写台账块数失败 %s: %s", r["object_key"], exc)
                r["ledger_error"] = str(exc)
        results.append(r)
    
    # 全部建完再刷一次盘，确保新向量落盘
    indexer.vector_store.flush()

    # 此刻值例：1 个失败 → [{"object_key": "...", "ok": False, "error": "..."}]
    failures = [r for r in results if not r["ok"]]
    # 向量重建成功但 PG 台账回写失败的行；与 failures 分开统计，方便定位问题在哪一边
    ledger_failures = [r for r in results if r["ok"] and r.get("ledger_error")]
    return {
        "total": total,
        "succeeded": total - len(failures),
        "failed": len(failures),
        "elapsed_sec": round(time.time() - started, 1),
        "failures": failures,
        "ledger_failed": len(ledger_failures),
        "ledger_failures": ledger_failures,
    }




def main() -> int:
    """命令行入口。

    返回退出码而不是直接 sys.exit()，是为了让这个函数可以被测试调用。
    退出码约定：0 = 全部成功，1 = 有失败，2 = 用户取消。
    cron 定时任务靠退出码判断要不要告警。

    Returns:
        int: 进程退出码。
    """
    # 语法：argparse.ArgumentParser 解析命令行参数
    parser = argparse.ArgumentParser(description="向量库全量重建")
    # action="store_true"：传了 --dry-run 就是 True，没传是 False
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不动 Milvus")
    # 自动任务里跳过交互确认；此刻值：传了 --yes → True
    parser.add_argument("--yes", action="store_true", help="跳过二次确认（cron 用）")
    # default=None：没传 --only 时为 None，表示全量
    parser.add_argument("--only", default=None, help="只重建指定的 object_key")
    args = parser.parse_args()

    # 语法：logging.basicConfig 配置根日志格式
    # 此刻值：例「2026-12-25 03:00:01 [INFO] __main__: 已清空 66 个文档的向量」
    # 为什么：脚本直接跑在终端，日志要带时间戳，方便事后对照 runbook
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # httpx 默认每个请求打一条 INFO（检索/模型调用频繁），重建时会把进度刷没；
    # 调到 WARNING 只留真正的异常，减少屏幕噪声。
    # .setLevel(logging.WARNING)只输出 WARNING 及以上级别的日志，不再刷 INFO 请求行
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # 先读台账：--only 时只拿一个文档；此刻值例：66 条或 1 条
    docs = list_source_documents(args.only)
    if not docs:
        print("台账里没有可重建的文档。")
        return 0

    # dry-run 不动数据所以不用确认；真正删数据前必须过一次确认
    # 如果不是 dry-run，并且用户没有确认 → 才进取消分支。
    if not args.dry_run and not confirm_destructive(len(docs), args.yes):
        print("已取消。")
        # 退出码 2 表示人为取消：cron 看到 2 不该发告警
        return 2

    # 主流程；dry-run 时只打印不连接 Milvus/MinIO
    summary = rebuild_all(docs, dry_run=args.dry_run)

    # 语法：f-string 里可以换行拼接；输出统一汇总
    # 此刻值例：共 66 个，成功 65，失败 1，耗时 312.4s
    print(
        f"\n完成：共 {summary['total']} 个，"
        f"成功 {summary['succeeded']}，失败 {summary['failed']}，"
        f"耗时 {summary['elapsed_sec']}s"
    )
    # 把每个失败文档和原因单独打出来，方便复制去排查
    for f in summary["failures"]:
        print(f"  失败：{f['object_key']}  {f['error']}")
    # 向量重建成功但 PG 台账块数回写失败的文档
    ledger_failures = summary.get("ledger_failures", [])
    for f in ledger_failures:
        print(f"  台账回写失败：{f['object_key']}  {f.get('ledger_error')}")

    # 退出码 1 表示有文档失败或台账回写失败，cron 看到 1 要告警
    return 1 if (summary["failed"] or summary.get("ledger_failed")) else 0


if __name__ == "__main__":
    sys.exit(main())
