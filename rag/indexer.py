"""
文档索引器 — 串联 Parser → Chunker → Embedding → VectorStore 的摄入管线

这是路线1（文档摄入）的顶层编排者，负责：
  1. 接收原始文件字节 → 解析 → 分块 → 向量化 → 写入 MinIO + Milvus
  2. MD5 去重：相同内容自动跳过；内容更新时先写新版本成功，再按旧行 id 删旧向量
  3. 文档删除：一键清理 MinIO + Milvus（PG 台账由 app.py 维护）

数据流（单向管道）：
  file_data (bytes)
    → ParserCoordinator.parse()
    → split_by_type()        [语义分块]
    → build_parent_child()   [父子块构建]
    → EmbeddingService.embed()
    → MinioClient.upload()                     [同 key 覆盖旧文件]
    → MilvusVectorStore.insert_parent_child()  [写入新向量]
    → flush()                                  [刷盘]
    → delete_by_ids()                          [更新时删旧行 id]

设计原则：
  - 编排者不写业务逻辑：解析/分块/向量化/存储的具体实现都在各自模块里
  - 本模块只负责"调度的顺序"和"异常的传递"
  - 每个步骤失败时明确报错，方便定位是哪个环节出的问题
"""

import hashlib
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from rag.config import Config
from rag.parser.coordinator import DocumentParserCoordinator
from rag.chunker.semantic_splitter import split_by_type, split_text
from rag.chunker.parent_child_builder import build_parent_child
from rag.embedding import EmbeddingService
from rag.storage.vector_store import MilvusVectorStore
from rag.storage.minio_client import MinioClient

logger = logging.getLogger(__name__)

# ── 模块级常量 ──────────────────────────────────────────────────────

# 文件扩展名 → MIME 类型映射（MinIO 上传时需要）
CONTENT_TYPE_MAP: Dict[str, str] = {
    ".pdf":  "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc":  "application/msword",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls":  "application/vnd.ms-excel",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".ppt":  "application/vnd.ms-powerpoint",
    ".md":   "text/markdown",
    ".txt":  "text/plain",
}


# ═══════════════════════════════════════════════════════════════════════
# 模块级工具函数
# ═══════════════════════════════════════════════════════════════════════

def _compute_md5(data: bytes) -> str:
    """计算字节数据的 MD5 哈希值。

    用于判断同名文件内容是否变化：索引时 MD5 存进 Milvus，同名文件再次上传时
    把新内容的 MD5 与旧 MD5 比较，相同则跳过，不同则按更新处理。
    （MD5 只由字节内容决定，与上传时间、文件名、上传次数无关。）

    Args:
        data: 文件的原始字节内容

    Returns:
        32 位十六进制 MD5 字符串（小写），如 "d41d8cd98f00b204e9800998ecf8427e"
    """
    # TODO(human): 用 hashlib.md5(data).hexdigest() 计算并返回
    return hashlib.md5(data).hexdigest()


def _build_object_key(filename: str) -> str:
    """根据文件名构建 MinIO 对象路径。

    路径格式：documents/YYYY/MM/<basename>
    按年月分目录，方便在 MinIO 里按时间浏览。
    文件名会先用 os.path.basename 清洗，防止 "../" 或路径分隔符造成 object_key 越界。

    Args:
        filename: 原始文件名（如 "学习笔记.md"）

    Returns:
        MinIO object_key（如 "documents/2026/06/学习笔记.md"）
    """
    # TODO(human): 1. 用 datetime.now() 获取当前年月
    # 2. 拼接 f"documents/{year}/{month:02d}/{filename}"
    # 3. 返回路径字符串
    # 只取文件名本身，防止客户端伪造 "../" 或路径分隔符造成 object_key 越界；
    # 同时兼容 Windows 风格的 "\" 分隔符
    safe_name = os.path.basename(filename.replace("\\", "/")) or "file"
    now = datetime.now()
    year = now.year     # 此刻例如 2026
    month = now.month   # 此刻例如 12
    # 我们关心的是文件“什么时候索引的”，而不是“文件什么时候创建的”
    # 0：用零填充（zero-padding）。2：总宽度为 2 位。d：十进制整数（decimal）
    index_path = f"documents/{year}/{month:02d}/{safe_name}"    # 同名跨月会变成不同 object_key
    return index_path


# ═══════════════════════════════════════════════════════════════════════
# DocumentIndexer — 文档摄入编排者
# ═══════════════════════════════════════════════════════════════════════

class DocumentIndexer:
    """文档摄入编排者。

    持有四个子模块的引用，按固定顺序调度它们完成文档摄入管线。
    每个子模块各司其职，本类只负责"谁先谁后"和"中间数据怎么传递"。

    Attributes:
        parser: 文档解析协调器（策略模式，4 种解析器）
        embedder: 文本向量化服务（BGE local / API 双模式）
        vector_store: Milvus 向量存储（父子双集合）
        minio: MinIO 对象存储客户端
    """

    def __init__(self) -> None:
        """初始化所有子模块。

        四个子模块的初始化顺序无关紧要（它们之间没有依赖关系）。
        每个子模块的构造函数内部会处理自己的连接/配置（如 Milvus 连接、
        MinIO bucket 创建、BGE 模型加载等）。

        Raises:
            ConnectionError: Milvus 或 MinIO 不可达时由子模块抛出
            Exception: 嵌入模型加载等子模块初始化失败
        """
        # 1. 创建 ParserCoordinator 实例 → self.parser
        # 2. 创建 EmbeddingService 实例 → self.embedder
        # 3. 创建 MilvusVectorStore 实例 → self.vector_store
        # 4. 创建 MinioClient 实例 → self.minio
        self.parser = DocumentParserCoordinator()
        self.embedder = EmbeddingService()
        self.vector_store = MilvusVectorStore()
        self.minio = MinioClient()

    def index_document(
        self,
        file_data: bytes,
        filename: str,
        chunk_params: Optional[Dict[str, Any]] = None,
        object_key: Optional[str] = None,       # 传了就用指定路径，不传保持按日期生成
    ) -> Dict[str, Any]:
        """完整文档摄入管线：解析 → 分块 → 向量化 → 双存储。

        这是 DocumentIndexer 的核心方法，也是对外的主要入口。
        调用方只需传入文件字节和文件名，其余全部自动处理。

        处理流程：
          1. 计算 MD5 + 提取文件类型 + 构建 object_key
          2. MD5 去重检查（只判定，不删旧数据）：
             - 新文件（未索引过）→ 正常走完整管线
             - 内容相同：已索引且 MD5 相同 → 跳过，返回 status="skipped"
             - 内容更新：已索引但 MD5 不同 → 标记 is_update=True，旧数据先不删
          3. ParserCoordinator.parse() → 纯文本
          4. split_by_type() → 语义块列表
          5. build_parent_child() → 父块列表 + 子块列表
          6. EmbeddingService.embed() 分别向量化父子块文本并校验数量
          7. _prepare_chunks_for_milvus() → 组装 Milvus 字典列表
          8. 更新时备份旧状态：旧向量行 id + 旧 MinIO 原始文件字节
          9. 写入新版本：MinIO 同 key 覆盖 → insert_parent_child() → flush()；
             失败则删除已写入的新向量（若有）并恢复旧 MinIO 字节，然后重新抛出异常
         10. 新版本刷盘成功后，按旧行 id 删除旧版本向量（删旧失败只记日志）

        Args:
            file_data: 文件的原始字节内容
            filename: 原始文件名（如 "学习笔记.md"）
            chunk_params: 可选切分参数（8.1 灌库提案 切片1 传入）；不传则用 Config 默认值
                {chunk_strategy, parent_size, parent_overlap, child_size, child_overlap}
            object_key: 可选写入目标路径（切片 2 同名 upsert 传旧文档路径，复用同一篇；
                不传保持旧行为，按当天日期生成 documents/YYYY/MM/文件名）

        Returns:
            正常写入/更新时返回：
            {
                "status": "new" | "updated",
                "object_key": "documents/2026/06/学习笔记.md",
                "file_md5": "d41d8cd...",
                "file_type": ".md",
                "parent_count": 3,
                "child_count": 12,
                "message": "索引完成：3 个父块，12 个子块",
            }
            内容相同跳过时只返回：
            {"status": "skipped", "object_key": "...", "message": "文件已存在，跳过索引"}

        Raises:
            ValueError: 文件类型不支持（不在 ALLOWED_EXTENSIONS 中）
            ValueError: 解析/分块后内容为空
            ConnectionError: Milvus 或 MinIO 不可达
            Exception: 嵌入模型加载失败 / 写入新版本失败（已尽力回滚后原样抛出）
        """
        # TODO(human): 实现完整的 8 步摄入管线
        # 提示 1：file_type 从 filename 后缀提取，用 os.path.splitext()
        # 提示 2：content_type 从 CONTENT_TYPE_MAP 读取，取不到用 "application/octet-stream"
        # 提示 3：embed() 接受 List[str]，返回 List[List[float]]
        # 提示 4：调用 _prepare_chunks_for_milvus() 完成 dataclass → dict 转换
        # 提示 5：父块和子块的文本数量可能不同，embed 要分别调用
        # 提示 6：Config.ALLOWED_EXTENSIONS 检查文件类型是否允许上传的
        # 提示 7：检查向量化结果数量是否与文本数量一致
        # ========================= 第一阶段：准备工作 =========================

        # 开头加一个变量追踪文件状态
        is_update = False

        # 1.1 获取文件后缀。[0] 文件名  [1] 后缀（含点号）
        file_type = os.path.splitext(filename)[1].lower()
        if file_type not in Config.ALLOWED_EXTENSIONS:
            raise ValueError(f"文件类型 {file_type} 不支持")
        

        # 1.2 获取文件内容类型。未知类型有兜底
        content_type = CONTENT_TYPE_MAP.get(file_type, "application/octet-stream")

        # 1.3 计算文件 MD5 和构建 object_key（minio对象路径）
        file_md5 = _compute_md5(file_data)
        # 切片 2：同名 upsert 传入旧文档 object_key 作为写入目标；不传保持旧行为按日期生成
        object_key = object_key or _build_object_key(filename)    # 此刻 = 目标路径，例 "documents/2026/12/笔记.md"

        # 2. MD5 去重检查（#24：原来要「查存在 + 全量拉所有文档 md5」两次查询，合并成一次单条查询）
        # 此刻值例：新文档 → existing_md5=None；同名同内容 → existing_md5="v1的md5"
        existing_md5 = self.vector_store.get_indexed_doc_md5(object_key)
        if existing_md5 is not None:                       # 非 None 表示 Milvus 里已有该 object_key
            if existing_md5 == file_md5:                   # 根据 md5 判断内容是否仍是同一版
                return {"status": "skipped", "object_key": object_key, "message": "文件已存在，跳过索引"}
            else:
                # 内容变了：先记下“这是更新”，旧数据原封不动
                is_update = True                        # 先只记下“这是更新”，MinIO、Milvus、PG三边还全是旧文件的状态

        # 3. 解析文档。返回纯文本字符串
        text = self.parser.parse(file_data, file_type)
        if not text or not text.strip():
            raise ValueError("解析后内容为空")

        # ========================= 第二阶段：分块 + 向量化 =========================
        # 8.1 灌库提案可以传自定义切分参数；不传时保持旧行为（原调用签名）
        params = chunk_params or {}
        if params:
            # 从参数里取切分配置；缺的键回退到 rag/config.py 的全局默认值
            child_size = int(params.get("child_size", Config.CHILD_CHUNK_SIZE))
            child_overlap = int(params.get("child_overlap", Config.CHILD_CHUNK_OVERLAP))
            parent_size = int(params.get("parent_size", Config.PARENT_CHUNK_SIZE))
            parent_overlap = int(params.get("parent_overlap", Config.PARENT_CHUNK_OVERLAP))
            strategy = params.get("chunk_strategy", "markdown")

            # 4. 语义分块。根据提案策略或文件类型选择分块方法
            if strategy == "text":
                # 纯文本递归切：只按字符数和重叠切，不管标题
                chunks = split_text(text, chunk_size=child_size, chunk_overlap=child_overlap)
            else:
                # markdown 策略：按文件类型分派（md/pdf/docx 按标题切，txt 走纯文本）
                chunks = split_by_type(text, file_type, chunk_size=child_size, chunk_overlap=child_overlap)

            # 5. 父子块构建。Tuple[List[ParentChunk], List[ChildChunk]]
            parents, children = build_parent_child(
                chunks,
                filename,
                parent_size=parent_size,
                parent_overlap=parent_overlap,
                child_size=child_size,
                child_overlap=child_overlap,
            )
        else:
            # 旧调用方（app.py 旧上传路径）：不传 chunk_params，保持原来的默认参数行为
            chunks = split_by_type(text, file_type)
            parents, children = build_parent_child(chunks, filename)

        # 6. 向量化（父子分别 embed）
        parent_texts = [p.content for p in parents]
        child_texts = [c.content for c in children]
        parent_vectors = self.embedder.embed(parent_texts)
        child_vectors = self.embedder.embed(child_texts)

        # 校验：向量数和文本数要一致
        # 个文本生成一个向量。embed() 的契约就是 List[str]  → List[List[float]]，一一对应
        if len(parent_vectors) != len(parent_texts):
            raise ValueError(f"父块向量化异常：{len(parent_texts)} 个文本 -> {len(parent_vectors)} 个向量")
        if len(child_vectors) != len(child_texts):
            raise ValueError(f"子块向量化异常：{len(child_texts)} 个文本 → {len(child_vectors)} 个向量")


        # 让 parent_dicts、child_dicts 在“备份+写存储”之前就准备好。
        parent_dicts, child_dicts = self._prepare_chunks_for_milvus(
            parents, children, parent_vectors, child_vectors, 
            doc_name=filename, 
            doc_path_name=object_key, 
            doc_type=file_type, 
            doc_md5=file_md5
        )


        # ========================= 第三阶段： 双存储写入 =========================
        # 6.5 更新前备份旧状态：旧向量行 id + 旧 MinIO 原始文件字节
        old_parent_ids: List[int] = []          # 新文件（is_update=False）一直空列表，更新时稍后填成 [101]
        old_child_ids: List[int] = []           # 更新时填成 [201, 202, 203]
        old_file_data: Optional[bytes] = None    #  Optional[bytes] 表示“要么 bytes（二进制字节串），要么 None”；初始 None；更新时若旧文件存在，填成 v1文件完整字节，如 b"# 笔记\nv1 内容..."

        if is_update:   # 更新（v2）的情况需要备份
            old_ids = self.vector_store.get_doc_row_ids(object_key)     # object_key 例 "documents/2026/12/笔记.md"
            # 返回例 {"parent_ids": [101], "child_ids": [201, 202, 203]}，赋给 old_ids
            old_parent_ids = old_ids["parent_ids"]
            old_child_ids = old_ids["child_ids"]

            # 开始尝试备份 MinIO 旧字节：读 MinIO 也可能失败（网络/文件不存在）
            try:    
                if self.minio.exists(object_key):   # 问 MinIO 这个 key 有没有对象
                    old_file_data = self.minio.download(object_key)     # 把 v1 文件下载成 bytes，例 b"v1 原始字节..."
            except Exception as e:   # e 是异常对象，进入处理，不往上抛
                # 兜底：备份失败不阻塞更新；只是失败回滚时无法恢复旧 MinIO 文件
                logger.warning("备份旧 MinIO 文件失败（后续将无法恢复旧文件）: %s", e)


        # 7-8. 写新版本：MinIO 同 key 覆盖 -> Milvus 写新行 -> flush 刷盘
        new_parent_ids: List[int] = []  # 新插入的父块行 id，例  [305]
        new_child_ids: List[int] = []   # 例 [401, 402, 403]
        minio_uploaded = False  # False 表示“还没把新版传到 MinIO”；只有 minio.upload() 成功才改 True

        # 新版三步走：MinIO -> Milvus -> flush
        try:    
            # file_data=v2 文件字节，object_key="documents/2026/12/笔记.md"（和 v1 同一个key，put_object 直接覆盖这个对象），
            #   content_type="text/markdown"（从扩展名 .md 查CONTENT_TYPE_MAP 得的）；执行后 MinIO 变成 v2 字节
            self.minio.upload(file_data, object_key, content_type)
            minio_uploaded = True   # MinIO 上传成功
            result = self.vector_store.insert_parent_child(parent_dicts, child_dicts)   # parent_dicts、child_dicts 是第 6.5 步之前由_prepare_chunks_for_milvus() 组装好的字典列表，内容都带 doc_md5=v2的md5；
            # 返回例 {"parent_count": 1, "child_count": 3, "parent_ids": [305], "child_ids": [401, 402, 403]}，赋给 result

            new_parent_ids = result.get("parent_ids", [])   # 把新父块行 id 取出来，例 [305]
            new_child_ids = result.get("child_ids", [])     # 例 [401, 402, 403]
            self.vector_store.flush()       # 把内存里的新数据刷到磁盘，确保新版持久化；此时 MinIO=v2、Milvus=旧行+新行、PG=v1
            
        except Exception: 
            # 兜底回滚 1：清掉可能已写入的新向量
            if new_parent_ids or new_child_ids:
                # 删除新向量这一步可能失败
                try: 
                    self.vector_store.delete_by_ids(new_parent_ids, new_child_ids)  # 把Milvus恢复成只有旧行

                except Exception as rollback_err:
                    # logger.exception 记录 ERROR 级别并附带异常堆栈
                    logger.exception("回滚新向量失败，可能残留半套新数据: %s", rollback_err)


            # 兜底回滚 2：MinIO 已被覆盖过才需要换回旧字节
            if is_update and minio_uploaded and old_file_data is not None:
                # 三个条件都满足才恢复 MinIO：① 是更新（新文件没有旧版）；
                # ② MinIO 上传确实成功过（否则旧字节还在 MinIO，不用恢复）；
                # ③ 备份成功拿到了旧字节（is not None）；用 is not None 而不是 if old_file_data，是因为有些文件字节理论上可能为空，用is not None 表达“真的有备份对象”

                try:
                    # 把旧字节 old_file_data 通过同一个 object_key 再上传一次，覆盖掉刚才写入的 v2 字节，MinIO 回到 v1
                    self.minio.upload(old_file_data, object_key, content_type) 
                except Exception as restore_err:
                    # 记录带堆栈的错误日志
                    logger.exception("恢复旧 MinIO 文件失败：%s", restore_err)  
            
            raise   # 裸 raise：把 try 里最开始那个异常（比如 Milvus 插入失败）原样向上抛；app.py:722 的 await run_in_threadpool(indexer.index_document, ...) 会收到异常，上传接口失败，
                    #       后续 app.py:733 的 PG UPSERT 不会执行；
                    #       此时三层状态：MinIO 已恢复 v1（若备份在）、Milvus 旧行没删、PG 没动 -> 全部还是 v1


        # 9. 新版本已成功刷盘 -> 按旧行 id 删旧版本向量
        if is_update and (old_parent_ids or old_child_ids):     # 只有更新且确实有旧行 id 才删
            try:
                self.vector_store.delete_by_ids(old_parent_ids, old_child_ids)  # 用旧 id 精确删除 v1 的行
            except Exception as e:
                # 新版本已生效，删旧失败只记录日志，不让上传接口失败
                logger.exception("清理旧版本向量失败（新版本已生效，旧行暂留）: %s", e) # 记错误堆栈日志后继续走下一步的 Return
        
        # 构造返回给 app.py upload_document() 的字典
        return {
            "status": "updated" if is_update else "new",
            "object_key": object_key,       # MinIO 对象路径，例 "documents/2026/12/笔记.md"；app.py 用它写 PG documents.object_key
            "file_md5": file_md5,           # 这次上传内容的 MD5，例 v2 的 md5；app.py 存进 PG
            "file_type": file_type,         # 文件类型，例 ".md"
            "parent_count": result["parent_count"],  # 父块数量，例 1；来自 insert_parent_child 返回值
            "child_count": result["child_count"],  # 子块数量，例 3
            "message": f"索引完成：{result['parent_count']} 个父块，{result['child_count']} 个子块",  # f-string 拼提示文字，例 "索引完成：1 个父块，3 个子块"
        }  # 返回字典结束；之后 app.py:733 用这些值去执行 PG 的 UPSERT（更新台账）





    def _prepare_chunks_for_milvus(
        self,
        parents: List[Any],        # List[ParentChunk]
        children: List[Any],       # List[ChildChunk]
        parent_vectors: List[List[float]],
        child_vectors: List[List[float]],
        doc_name: str,
        doc_path_name: str,
        doc_type: str,
        doc_md5: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """将父子块 dataclass + 向量 组装成 Milvus 能接受的 dict 列表。

        MilvusVectorStore.insert_parent_child() 期望的 dict 格式：
          - doc_name, doc_path_name, doc_type, doc_md5
          - content（文本）, content_vector（向量）
          - embedding_model（来自 Config.get_embedding_model_name()）
          - parent_id（父块）/ parent_id + child_id（子块）

        Args:
            parents: build_parent_child 返回的 ParentChunk 列表
            children: build_parent_child 返回的 ChildChunk 列表
            parent_vectors: 与 parents 一一对应的向量列表
            child_vectors: 与 children 一一对应的向量列表
            doc_name: 文档名（用于 Milvus 字段）
            doc_path_name: MinIO object_key
            doc_type: 文件类型（如 ".md"）
            doc_md5: 文件 MD5

        Returns:
            (parent_dicts, child_dicts) — 可直接传给 insert_parent_child()

        Raises:
            ValueError: 向量数量与 chunk 数量不匹配
        """
        # TODO(human): 1. 检查 len(parents) == len(parent_vectors) 和 len(children) == len(child_vectors)
        # 2. embedding_model = Config.get_embedding_model_name()
        # 3. 遍历 parents + parent_vectors：组装父块 dict 列表
        # 4. 遍历 children + child_vectors：组装子块 dict 列表
        # 5. 返回 (parent_dicts, child_dicts)
        # 提示：ParentChunk 有 .parent_id, .content 属性
        #       ChildChunk 有 .child_id, .parent_id, .content 属性
        # 1. 校验
        if len(parents) != len(parent_vectors) or len(children) != len(child_vectors):
            raise ValueError("向量数量与 chunk 数量不匹配")
        
        # 2. 向量模型配置
        embedding_model = Config.get_embedding_model_name()

        # 3. 组装父块子块dict列表
        parent_dicts = []
        # zip() 返回一个 zip 迭代器对象，每次迭代会产生一个元组
        for chunk, vec in zip(parents, parent_vectors):
            parent_dicts.append({
                "doc_name": doc_name,
                "doc_path_name": doc_path_name,
                "doc_type": doc_type,
                "doc_md5": doc_md5,
                "embedding_model": embedding_model,
                "parent_id": chunk.parent_id,
                "content": chunk.content,
                "content_vector": vec,
            })
        
        child_dicts = []
        for chunk, vec in zip(children, child_vectors):
            child_dicts.append({
                "doc_name": doc_name,
                "doc_path_name": doc_path_name,
                "doc_type": doc_type,
                "doc_md5": doc_md5,
                "embedding_model": embedding_model,
                "parent_id": chunk.parent_id,
                "child_id": chunk.child_id,
                "content": chunk.content,
                "content_vector": vec,
            })

        return parent_dicts, child_dicts

    def delete_document(self, object_key: str) -> Dict[str, int]:
        """从 MinIO 和 Milvus 中删除一个文档的所有数据（整篇删除用，不在更新流程中调用）。

        执行顺序：先删 MinIO（原始文件），再删 Milvus（向量）。
        MinIO 的 remove_object 对不存在的对象静默忽略；但如果 MinIO 调用本身抛异常，
        会直接中断，不会执行后面的 Milvus 删除。
        更新文档时不要用本方法（新旧版本共享 object_key，会一起删掉），
        更新流程改用 get_doc_row_ids() + delete_by_ids() 按旧行 id 删除。

        Args:
            object_key: MinIO 对象路径（如 "documents/2026/06/学习笔记.md"）

        Returns:
            {
                "minio_deleted": 1,     # 固定为 1（MinIO 删除无返回值，按静默删除计）
                "parent_deleted": 3,
                "child_deleted": 12,
            }

        Raises:
            ValueError: object_key 为空时抛出
            Exception: MinIO 或 Milvus 删除失败时向上抛出
        """
        # TODO(human): 1. 检查 object_key 非空
        # 2. MinIO: self.minio.delete(object_key)  # 文件不存在时静默忽略
        # 3. Milvus: self.vector_store.delete_by_doc_path(object_key)
        # 4. 返回删除计数
        if not object_key:
            raise ValueError("object_key 为空")

        # MinIO 删除 — 文件不存在时静默忽略
        # minio_deleted_result = self.minio.delete(object_key)
        self.minio.delete(object_key)

        
        # Milvus 删除 — 尽力清理
        # 返回 {"parent_deleted": N, "child_deleted": M}
        vector_deletion_result = self.vector_store.delete_by_doc_path(object_key)
        return {
            # "minio_deleted": minio_deleted_result + "minio是静默删除应该不会返回值",
            "minio_deleted": 1,
            "parent_deleted": vector_deletion_result["parent_deleted"],
            "child_deleted": vector_deletion_result["child_deleted"],
        }
