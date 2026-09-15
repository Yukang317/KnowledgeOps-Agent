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
from typing import Any

from db import list_documents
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
    # TODO(human): 调 db.list_documents()，若 only 非空则过滤出 object_key 匹配的那一条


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
    # TODO(human): assume_yes 为真直接返回 True；
    #              否则 print 警告信息 + input() 要求输入 "yes"，匹配才返回 True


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


def main() -> int:
    """命令行入口。

    返回退出码而不是直接 sys.exit()，是为了让这个函数可以被测试调用。
    退出码约定：0 = 全部成功，1 = 有失败，2 = 用户取消。
    cron 定时任务靠退出码判断要不要告警。

    Returns:
        int: 进程退出码。
    """
    # TODO(human): argparse 定义 --dry-run / --yes / --only 三个参数，
    #              配 logging.basicConfig，调 list_source_documents →
    #              confirm_destructive → rebuild_all，按结果返回退出码


if __name__ == "__main__":
    sys.exit(main())
