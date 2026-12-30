"""
Milvus 向量存储封装 — 父子双 Collection

核心功能：
  1. 文档摄入：将父子分块向量写入 Milvus（parent_chunks + child_chunks）
  2. 知识检索：子集合语义搜索 → 通过 parent_id 回溯父块获取完整上下文
  3. 文档管理：支持按路径删除、存在 去重
  4. 生命周期：flush 刷盘、load/release 内存管理

技术架构：
  - 双 Collection 设计：child_chunks(512 tokens) 用于精准检索，parent_chunks(2048 tokens) 提供完整上下文
  - 索引策略：IVF_FLAT + IP（内积），适配 BGE 归一化向量
  - 检索链路：query_vector → child_collection.search() → parent_id 去重 → parent_collection.query()
  - 字段设计：doc_path_name 作为唯一标识，支持增量更新和删除

使用场景：
  - RAG 系统文档索引：parse → chunk → embed → insert_parent_child()
  - 智能问答检索：embed(query) → search() → 返回父子块组合结果
  - 文档更新：get_doc_row_ids() 备份旧行 id → 写新版本 → delete_by_ids() 删旧行；整篇删除：delete_by_doc_path()

依赖服务：
  - Milvus 向量数据库（HTTP 连接）
  - BGE embedding 模型（1024 维向量）
"""

import logging
from typing import Any, Dict, List, Optional
import json

from pymilvus import DataType, MilvusClient

from rag.config import Config

logger = logging.getLogger(__name__)

# 子块召回倍率：同一个父块会切成多个子块，如果只召回 top_k 个子块，
# 它们可能全落在少数几个父块上，按 parent_id 去重后结果就不足 top_k 条。
# 所以先多召回 RECALL_FACTOR 倍子块，去重后再截断到 top_k 个父块。
RECALL_FACTOR = 3

# Milvus search 单次 limit 的服务端硬上限（16384），防止 top_k 很大时请求被拒
MAX_SEARCH_LIMIT = 16384


# 模块级辅助函数
def _delete_count(result: Any) -> int:          # 名字前的下划线表示“内部辅助用”
    """兼容 pymilvus 两种 delete 返回：dict 或历史版本的主键列表。

    pymilvus 3.0 的 delete 正常返回 {"delete_count": N}；
    有些版本/服务端会返回被删除的主键列表，统一转成数量。

    Args:
        result: delete 接口返回值，可能是 dict（含 "delete_count"）或主键 id 列表

    Returns:
        删除的行数（int）；无法识别类型时返回 0
    """
    if isinstance(result, dict):    # 如果 result 是字典
        return result.get("delete_count", 0)    # 例 {"delete_count": 3} -> 3

    if isinstance(result, list):    #  旧版 pymilvus 可能返回被删的主键 id 列表，例 [201,202,203]
        return len(result)      # 返回列表长度；例 [201,202,203] -> 3
    
    return 0    # 以上两种都不是，兜底返回 0，保证函数一定返回整数，不会返回 None 让调用方计数出错





class MilvusVectorStore:
    """Milvus 向量存储 — 管理 parent_chunks 和 child_chunks 两个 Collection。

    每个 Collection 包含 Schema 字段（id, doc_name, doc_path_name, doc_type,
    doc_md5, parent_id/child_id, content, content_vector, embedding_model）
    以及 IVF_FLAT + IP 索引。

    Attributes:
        client: MilvusClient 实例（HTTP 连接，非 gRPC）
        parent_collection: 父集合名称（来自 Config）
        child_collection: 子集合名称（来自 Config）
        parent_schema: 父集合的 CollectionSchema（_init_collections 后可用）
        child_schema: 子集合的 CollectionSchema（_init_collections 后可用）
    """

    # ── 字段长度常量 ──────────────────────────────────────────────
    MAX_DOC_NAME_LEN = 500       # 文档名最大长度
    MAX_DOC_PATH_LEN = 1000      # MinIO object_key 最大长度
    MAX_DOC_TYPE_LEN = 50        # 文件类型（pdf/docx/md/txt）
    MAX_BUSINESS_ID_LEN = 200    # parent_id / child_id 最大长度
    MAX_CONTENT_LEN = 65535      # VARCHAR 上限（Milvus 限制）
    MAX_EMBEDDING_MODEL_LEN = 100  # 模型名最大长度

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[str] = None,
        db_name: Optional[str] = None,
    ) -> None:
        """初始化 Milvus 客户端并创建/加载 Collection。

        连接 Milvus 后调用 _init_collections() 确保两个 Collection
        和索引存在（幂等操作）。同时将 Schema 存入实例变量供后续复用。

        Args:
            host: Milvus 服务地址，默认从 Config.MILVUS_HOST 读取
            port: Milvus 服务端口，默认从 Config.MILVUS_PORT 读取
            db_name: 数据库名，默认从 Config 推断（当前未配置则用 "default"）

        Raises:
            ConnectionError: Milvus 服务不可达时抛出
        """
        # TODO(human): 用 MilvusClient 连接 Milvus → 存 self.client → 调 _init_collections()
        # 提示：host/port 用传入参数或 Config 默认值，db_name 用传入或默认 "default"
        # _init_collections() 会设置 self.parent_schema 和 self.child_schema
        host = host or Config.MILVUS_HOST
        port = port or Config.MILVUS_PORT
        db_name = db_name or Config.MILVUS_DB_NAME

        try:
            uri = f"http://{host}:{port}"

            # 先用 default 库连接，检测目标数据库是否存在，不存在则创建
            tmp_client = MilvusClient(uri=uri, db_name="default")
            existing_dbs = tmp_client.list_databases()
            if db_name not in existing_dbs:
                tmp_client.create_database(db_name)
                logger.info(f"Milvus 数据库 {db_name} 创建成功")

            # pymilvus 用 uri 参数，不是分开的 host/port
            self.client = MilvusClient(uri=f"http://{host}:{port}", db_name=db_name)
            self._init_collections()
        except Exception as e:
            raise ConnectionError(f"无法连接到 Milvus: {e}")



    # ═══════════════════════════════════════════════════════════════
    # Schema 构建
    # ═══════════════════════════════════════════════════════════════

    def _build_parent_schema(self) -> Any:
        """构建 parent_chunks Collection 的 Schema。

        parent_chunks 字段（9 个）：
          - id: INT64 主键，自增（auto_id=True）
          - doc_name: VARCHAR(500)
          - doc_path_name: VARCHAR(1000)，MinIO object_key，用于删除/更新的唯一标识
          - doc_type: VARCHAR(50)，文件类型
          - doc_md5: VARCHAR(32)，文件 MD5 去重
          - parent_id: VARCHAR(200)，业务 ID: "{doc_name}_parent_{i}"
          - content: VARCHAR(65535)，父块完整文本
          - content_vector: FLOAT_VECTOR(1024)，BGE 向量
          - embedding_model: VARCHAR(100)，记录向量生成模型

        Returns:
            pymilvus.CollectionSchema 对象（尚未创建，仅定义结构）

        Raises:
            ValueError: EMBEDDING_DIM 不是正数时抛出
        """
        # TODO(human): 1. 用 MilvusClient.create_schema(auto_id=True) 创建 schema
        # 2. schema.add_field("id", DataType.INT64, is_primary=True)
        # 3. 依次添加 8 个字段（上面列出的，跳过 id）
        # 4. 返回 schema
        # 提示：content_vector 的 dim 从 Config.EMBEDDING_DIM 读取
        parent_schema = MilvusClient.create_schema(auto_id = True)
        parent_schema.add_field("id", DataType.INT64, is_primary=True)
        parent_schema.add_field("doc_name", DataType.VARCHAR, max_length=self.MAX_DOC_NAME_LEN)
        parent_schema.add_field("doc_path_name", DataType.VARCHAR, max_length=self.MAX_DOC_PATH_LEN)
        parent_schema.add_field("doc_type", DataType.VARCHAR, max_length=self.MAX_DOC_TYPE_LEN)
        parent_schema.add_field("doc_md5", DataType.VARCHAR, max_length=32)
        parent_schema.add_field("parent_id", DataType.VARCHAR, max_length=self.MAX_BUSINESS_ID_LEN)
        parent_schema.add_field("content", DataType.VARCHAR, max_length=self.MAX_CONTENT_LEN)
        parent_schema.add_field("content_vector", DataType.FLOAT_VECTOR, dim=Config.EMBEDDING_DIM)
        parent_schema.add_field("embedding_model", DataType.VARCHAR, max_length=self.MAX_EMBEDDING_MODEL_LEN)
        return parent_schema


    def _build_child_schema(self) -> Any:
        """构建 child_chunks Collection 的 Schema。

        child_chunks 字段（10 个）：
          - id: INT64 主键，自增
          - doc_name: VARCHAR(500)
          - doc_path_name: VARCHAR(1000)，MinIO object_key
          - doc_md5: VARCHAR(32)，文件 MD5（去重 / 版本判断用）
          - parent_id: VARCHAR(200)，关联父块的业务 ID（检索后回溯用）
          - child_id: VARCHAR(200)，子块业务 ID: "{parent_id}_child_{j}"
          - doc_type: VARCHAR(50)，文件类型，支持搜索时按类型过滤
          - content: VARCHAR(65535)，子块文本（512 tokens）
          - content_vector: FLOAT_VECTOR(1024)
          - embedding_model: VARCHAR(100)

        Returns:
            pymilvus.CollectionSchema 对象

        Raises:
            ValueError: EMBEDDING_DIM 不是正数时抛出
        """
        # TODO(human): 与 _build_parent_schema 结构类似，但字段略有不同
        # 注意：用 child_id 替代 parent_id（child_id 才是 child 的业务主键）
        # parent_id 字段依然保留，用于回溯父块
        child_schema = MilvusClient.create_schema(auto_id = True)
        child_schema.add_field("id", DataType.INT64, is_primary=True)
        child_schema.add_field("doc_name", DataType.VARCHAR, max_length=self.MAX_DOC_NAME_LEN)
        child_schema.add_field("doc_path_name", DataType.VARCHAR, max_length=self.MAX_DOC_PATH_LEN)
        child_schema.add_field("doc_md5", DataType.VARCHAR, max_length=32)
        child_schema.add_field("parent_id", DataType.VARCHAR, max_length=self.MAX_BUSINESS_ID_LEN)
        child_schema.add_field("child_id", DataType.VARCHAR, max_length=self.MAX_BUSINESS_ID_LEN)
        child_schema.add_field("doc_type", DataType.VARCHAR, max_length=self.MAX_DOC_TYPE_LEN)
        child_schema.add_field("content", DataType.VARCHAR, max_length=self.MAX_CONTENT_LEN)
        child_schema.add_field("content_vector", DataType.FLOAT_VECTOR, dim=Config.EMBEDDING_DIM)
        child_schema.add_field("embedding_model", DataType.VARCHAR, max_length=self.MAX_EMBEDDING_MODEL_LEN)
        return child_schema


    # ═══════════════════════════════════════════════════════════════
    # Collection 初始化
    # ═══════════════════════════════════════════════════════════════

    def _init_collections(self) -> None:
        """初始化父子两个 Collection（幂等操作）。

        流程：
        1. 构建两个 Schema → 存入 self.parent_schema / self.child_schema
        2. 对每个 Collection：不存在则创建 → 创建索引 → 加载到内存
        3. 已存在的 Collection：只做 load（不重复创建）

        设计要点：
        - 幂等：多次调用不会报错或重复创建
        - 自动 load：初始化后即可搜索（不需要手动调 load_collection）
        """
        self.parent_schema = self._build_parent_schema()
        self.child_schema = self._build_child_schema()
        self._create_collection_if_not_exists(Config.MILVUS_PARENT_COLLECTION, self.parent_schema)
        self._create_collection_if_not_exists(Config.MILVUS_CHILD_COLLECTION, self.child_schema)


    def _create_collection_if_not_exists(
        self, collection_name: str, schema: Any
    ) -> None:
        """检查 Collection 是否存在，不存在则创建 + 建索引 + 加载。

        完整流程（参考 mildoc 生产实践）：
          has_collection() → 不存在 → create_collection() → create_index() → load_collection()
          has_collection() → 存在   → load_collection()（若未加载）

        Args:
            collection_name: Collection 名称（如 "parent_chunks"）
            schema: pymilvus CollectionSchema 对象

        Raises:
            ConnectionError: Milvus 不可达
        """
        # TODO(human): 1. 用 self.client.has_collection(collection_name) 检查
        # 2. 不存在 → self.client.create_collection(collection_name, schema=schema)
        #    → self._create_index_if_not_exists(collection_name)
        # 3. self.client.load_collection(collection_name)  # 加载到内存
        # 提示：如果已存在，直接 load 即可（可能已经 load 了，再 load 一次无害）
        if not self.client.has_collection(collection_name):
            self.client.create_collection(collection_name, schema=schema)
        # 无论新建还是已存在，确保索引已建好再 load
        self._create_index_if_not_exists(collection_name)
        self.client.load_collection(collection_name)





    def _create_index_if_not_exists(self, collection_name: str) -> None:
        """为 Collection 的 content_vector 字段创建 IVF_FLAT 索引。

        索引参数（从 Config 读取）：
          - index_type: IVF_FLAT
          - metric_type: IP（内积，因为 BGE 已做 L2 归一化）
          - params: {"nlist": 1024}

        使用 self.client.list_indexes() 检查是否已有索引，避免重复创建。

        Args:
            collection_name: 要建索引的 Collection 名称

        Raises:
            ConnectionError: Milvus 不可达
        """

        # self.client.list_indexes(collection_name)
        indexes = self.client.list_indexes(collection_name)
        if "content_vector" not in indexes:
            index_params = self.client.prepare_index_params(
                "content_vector",
                index_type=Config.MILVUS_INDEX_TYPE,
                metric_type=Config.MILVUS_METRIC_TYPE,
                index_name="content_vector_index",
                params={"nlist": Config.MILVUS_INDEX_NLIST},
            )
            self.client.create_index(
                collection_name=collection_name,
                index_params=index_params,
            )




    # ═══════════════════════════════════════════════════════════════
    # 数据写入
    # ═══════════════════════════════════════════════════════════════

    def insert_parent_child(self, parent_chunks: List[Dict[str, Any]], child_chunks: List[Dict[str, Any]],) -> Dict[str, Any]:
        """分别向父子 Collection 批量写入数据。
        返回值多了 parent_ids / child_ids：Milvus 自动分配的主键 id，
        调用方（indexer）回滚新数据、更新后删旧版本时要按 id 精确操作。

        每个 chunk 字典必须包含：
          - doc_name: 来源文档名
          - doc_path_name: MinIO object_key
          - doc_type: 文件类型
          - doc_md5: 文件 MD5
          - content: 文本内容
          - content_vector: BGE 向量（List[float]）
          - embedding_model: 模型名
          - parent_id: 业务 ID（parent 必需；child 额外需要 child_id）

        Args:
            parent_chunks: 父块列表，每个元素含 content_vector 等字段
            child_chunks: 子块列表，每个元素额外含 parent_id + child_id

        Returns:
            {
                "parent_count": N,          # 父块插入条数
                "child_count": M,           # 子块插入条数
                "parent_ids": [int, ...],   # Milvus 自动分配的父块行主键 id
                "child_ids": [int, ...],    # Milvus 自动分配的子块行主键 id
            }

        Raises:
            ValueError: 列表为空或缺少必填字段
            ConnectionError: Milvus 不可达
            Exception: 插入失败；若子块插入失败，会先删除已插入的父块再原样抛出
        """
        # 1. 检查非空
        if not parent_chunks:
            raise ValueError("parent_chunks 列表为空，无法插入")
        if not child_chunks:
            raise ValueError("child_chunks 列表为空，无法插入")
        
        # 2. 数据插入到集合
        # 2.1 先插父块，并记下主键 id（后面回滚 / 更新完毕删旧版都要用）
        parent_result = self.client.insert(
            collection_name=Config.MILVUS_PARENT_COLLECTION,
            data=parent_chunks
        )
        # parent_result 例 {"insert_count": 1, "ids": [305]}
        parent_ids = parent_result.get("ids", [])
        
        # 2.2 再插子块；如果子块失败，把刚插进去的父块删掉，不留半套新数据
        try:
            child_result = self.client.insert(
                collection_name=Config.MILVUS_CHILD_COLLECTION,
                data=child_chunks
            )
        # xxxx_result的内容，pymvius会返回这个格式的字典。
        # {
        #     "insert_count": 3,        # ← 实际插入了几条
        #     "ids": [1, 2, 3],         # ← Milvus 自动分配的主键 ID
        # }
        except Exception:
            # 子块失败：把刚插进去的父块删掉，别留半套新数据
            if parent_ids:
                self.client.delete(
                    collection_name=Config.MILVUS_PARENT_COLLECTION,
                    ids=parent_ids
                )
            raise # 裸 raise：把刚才 except 捕获的原始异常原样重新抛出去；作用：先清理半套父块，再让调用方（indexer.py 的 try/except）知道“子块插入失败了”，不能当成功处理

        # 3. 返回条数 + 主键 id 列表
        return {
            "parent_count": parent_result["insert_count"],  # 取父块插入条数
            "child_count": child_result["insert_count"],    # 取子块插入条数
            "parent_ids": parent_ids,                       # 新父块行 id 列表
            "child_ids": child_result.get("ids", []),       # 新子块行 id 列表
        }



    # ═══════════════════════════════════════════════════════════════
    # 向量检索
    # ═══════════════════════════════════════════════════════════════

    def search(self, query_vector: List[float], top_k: int = 10, filter_expr: Optional[str] = None) -> List[Dict[str, Any]]:
        """在 child_collection 中检索 → 回溯 parent_collection 取完整父块。

        这是整个检索链路的入口：子块做语义匹配（精度高）→ 通过 parent_id
        回父集合取完整上下文。

        Args:
            query_vector: 查询向量（已做 L2 归一化，维度与 向量数据库中 Collection 一致）
            top_k: 最终返回的父块（去重后）条数上限，默认 10。
                   内部实际向 Milvus 召回 top_k * RECALL_FACTOR 个子块，
                   按 parent_id 去重（同一父块保留最高分子块）后再截断到 top_k 条，
                   这样即使多个子块属于同一父块，也能尽量返回满 top_k 个不同父块。
            filter_expr: Milvus 过滤表达式，如：
                'doc_type == ".md"' 或 'embedding_model == "bge-large-zh-v1.5"'
                传 None 则不添加额外过滤条件

        Returns:
            [
                {
                    "child_id": "...",
                    "parent_id": "...",
                    "child_content": "子块文本（512 tokens）",
                    "parent_content": "父块完整文本（2048 tokens）",
                    "doc_name": "来源文档名",
                    "doc_path_name": "MinIO object_key",
                    "doc_type": ".md",
                    "score": 0.92,  # IP 距离（越高越相似）
                },
                ...
            ]
            按 score 降序排列，最多 top_k 条（按 parent_id 去重后）

        Raises:
            ValueError: query_vector 维度不匹配
            ConnectionError: Milvus 不可达
        """
        search_params = {"nprobe": Config.MILVUS_SEARCH_NPROBE}
        # 默认过滤条件：只搜索当前 embedding 模型的向量
        # 如果调用方提供了额外过滤条件，则拼接上去
        expr = f'embedding_model == "{Config.get_embedding_model_name()}"'
        if filter_expr:
            expr += f" and {filter_expr}"
        
        # 此刻值举例：top_k=5 → fetch_k=15；top_k=100000 → 16384（防超过 Milvus 上限）。
        fetch_k = min(top_k * RECALL_FACTOR, MAX_SEARCH_LIMIT)

        results = self.client.search(
            collection_name=Config.MILVUS_CHILD_COLLECTION,
            data=[query_vector],
            anns_field="content_vector",    # ANN要搜索的字段
            limit=fetch_k,
            filter=expr,        # 搜索前过滤
            search_params=search_params, # IVF_FLAT索引搜索算法的参数配置
            output_fields=["child_id", "parent_id", "content", "doc_name",
                           "doc_path_name", "doc_type"],
        )
        # 每个命中（hit）有三个关键字段：（results内容）
        #   - "id"：Milvus 自动分配的主键
        #   - "distance"：相似度分数（IP 内积值，越大越相似）
        #   - "entity"：我们在 output_fields 中指定的字段

        # results[0] 可能是空的——一个命中都没有。这时候直接返回空列表 []，不用继续查父块
        if not results[0]:
            return []

        parent_ids = []
        # 因为只有一个查询向量，所以把所有命中的 parent_id 收集起来
        for hit in results[0]:
            parent_ids.append(hit["entity"]["parent_id"])
        
        # 去重
        parent_ids = list(set(parent_ids))
        parent_ids_str = json.dumps(parent_ids) # 自动处理引号

        # 返回一个列表
        parents = self.client.query(
            collection_name=Config.MILVUS_PARENT_COLLECTION,
            # filter 里用 in 的好处：一次查询就把所有父块都取回来了，不用循环发 N 次请求。
            filter=f'parent_id in {parent_ids_str}',
            output_fields=["parent_id", "content"],
        )

        # 先把父块查出来的结果转成{parent_id: content} 字典，方便查找
        parent_content_map = {}
        for p in parents:
            parent_content_map[p["parent_id"]] = p["content"]

        # 组装返回，同时对同一 parent_id 去重（只保留 score 最高那条）
        dedup = {}
        for hit in results[0]:
            pid = hit["entity"]["parent_id"]
            score = hit["distance"]

            # 同一个 parent_id 只保留分数最高的
            if pid not in dedup or score > dedup[pid]["score"]:
                dedup[pid] = {
                    "parent_id": pid,                                   # 
                    "child_id": hit["entity"]["child_id"], 
                    "child_content": hit["entity"]["content"],
                    "parent_content": parent_content_map.get(pid, ""),  # 从 map 里取父块的内容
                    "doc_name": hit["entity"]["doc_name"],
                    "doc_path_name": hit["entity"]["doc_path_name"],
                    "doc_type": hit["entity"]["doc_type"],
                    "score": score,                           # 相似度分数（IP 内积值，越大越相似）
                }
        # dedup的内容
        #   {
        #       "报告_A_p0": {
        #           "child_id": "报告_A_p0_c3",
        #           "parent_id": "报告_A_p0",
        #           "child_content": "子块 c3 的文本...",
        #           "parent_content": "父块 p0 的完整文本（2048 tokens）...",
        #           "doc_name": "Q4报告.md",
        #           "doc_path_name": "documents/2024/Q4报告.md",
        #           "doc_type": "md",
        #           "score": 0.92,
        #       },
        #       "报告_B_p0": {
        #           "child_id": "报告_B_p0_c5",
        #           "parent_id": "报告_B_p0",
        #           "child_content": "子块 c5 的文本...",
        #           "parent_content": "父块 p0 的完整文本...",
        #           "doc_name": "周报.md",
        #           "doc_path_name": "documents/2024/周报.md",
        #           "doc_type": "md",
        #           "score": 0.87,
        #       },
        #   }

        output = list(dedup.values())
        # 按 score 降序排列（search 默认降序，这里保险一下）
        output.sort(key=lambda x: x["score"], reverse=True)
        return output[:top_k]
        



        





    def query_all(
        self,
        collection_name: str,
        filter_expr: str = "",
        output_fields: Optional[List[str]] = None,
        batch_size: int = 1000,
    ) -> List[Dict[str, Any]]:
        """按主键游标分批拉取全量匹配行（不受单次 query limit 上限截断）。

        为什么不直接 client.query(limit=2000)：Milvus 单次 query 有上限，
        超过部分会被静默丢弃 —— 构建 BM25 时只拿到前 2000 个 chunk，
        后面的 chunk 关键词检索永远搜不到。query_iterator 内部用主键游标
        一批一批往下翻，数据再多也能拿全。

        Args:
            collection_name: 集合名
            filter_expr: 过滤表达式，空字符串表示不筛选
            output_fields: 要返回的字段列表
            batch_size: 每批拉取的行数

        Returns:
            全量匹配行的列表
        """
        rows: List[Dict[str, Any]] = []
        iterator = self.client.query_iterator(
            collection_name=collection_name,
            batch_size=batch_size,
            filter=filter_expr or "",
            output_fields=output_fields,
        )
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            iterator.close()
        return rows

    # ═══════════════════════════════════════════════════════════════
    # 文档删除与检查
    # ═══════════════════════════════════════════════════════════════

    def delete_by_doc_path(self, doc_path_name: str) -> Dict[str, int]:
        """删除指定文档在父子 Collection 中的所有向量。

        用于文档整篇删除时清理 Milvus 数据（由 indexer.delete_document 调用）。
        不要用于内容更新流程：新旧版本共享同一个 doc_path_name，按路径删会把
        新版也一起删掉；更新时应使用 get_doc_row_ids() + delete_by_ids() 按旧行 id 删。

        安全检查（来自 mildoc 的 _validate_path）：
          拒绝空字符串或空白字符串，防止误删全库。

        Args:
            doc_path_name: MinIO object_key（如 "documents/2024/notes.md"）

        Returns:
            {"parent_deleted": N, "child_deleted": M}

        Raises:
            ValueError: doc_path_name 为空或空白
            ConnectionError: Milvus 不可达
        """
        # TODO(human): 1. 安全检查：if not doc_path_name or not doc_path_name.strip() → raise ValueError
        # 2. 构建 filter_expr: f'doc_path_name == "{doc_path_name}"'
        # 3. 从 parent_collection 和 child_collection 分别删除
        #    self.client.delete(collection_name, filter=expr)
        # 4. 返回删除数量
        if not doc_path_name or not doc_path_name.strip():
            raise ValueError("doc_path_name 为空或空白")
        
        filter_expr = f'doc_path_name == "{doc_path_name}"'
        parent_result = self.client.delete(
            collection_name=Config.MILVUS_PARENT_COLLECTION, filter=filter_expr
        )
        child_result = self.client.delete(
            collection_name=Config.MILVUS_CHILD_COLLECTION, filter=filter_expr
        )
        # delete() 返回 {"delete_count": N}，和 insert() 返回格式一致
        return {
            "parent_deleted": parent_result["delete_count"],
            "child_deleted": child_result["delete_count"],
        }

    def get_doc_row_ids(self, doc_path_name: str) -> Dict[str, List[int]]:
        """查出某文档在父子集合里的所有主键 id（更新前备份旧 id 用）。
        
        为什么要先记 id：新版本和旧版本的 doc_path_name 是同一个字符串，
        写新之后不能按 doc_path_name 删旧（会把新的也删掉），只能按旧 id 删。

        Args:
            doc_path_name: MinIO object_key（如 "documents/2024/notes.md"）

        Returns:
            {
                "parent_ids": [101],            # 父集合中该文档的行主键 id 列表
                "child_ids": [201, 202, 203],   # 子集合中该文档的行主键 id 列表
            }

        Raises:
            ValueError: doc_path_name 为空或空白时抛出
            ConnectionError: Milvus 不可达
        """
        if not doc_path_name or not doc_path_name.strip():  # 判断空字符串？ / 全是空格？
            raise ValueError("doc_path_name 为空或空白")    # 抛异常告诉调用方参数非法

        filter_expr = f"doc_path_name == {json.dumps(doc_path_name)}"  # json.dumps 给字符串加双引号并转义内部引号，生成合法的 Milvus 过滤表达式
        parent_rows = self.query_all(
            collection_name=Config.MILVUS_PARENT_COLLECTION,
            filter_expr=filter_expr,    # 用过滤条件筛出对应文档的父块
            output_fields=["id"],
        )
        child_rows = self.query_all(
            collection_name=Config.MILVUS_CHILD_COLLECTION,
            filter_expr=filter_expr,
            output_fields=["id"],
        )

        return {
            "parent_ids": [row["id"] for row in parent_rows],
            "child_ids": [row["id"] for row in child_rows],
            # 例 [{"id":201},{"id":202},{"id":203}] -> [201, 202, 203]
        }

    def delete_by_ids(
        self,   # 当前 MilvusVectorStore 对象
        parent_ids: List[int],  # 要删的父块行 id 列表，
        child_ids: List[int],   # 要删的子块行 id 列表，例 [201, 202, 203]
    ) -> Dict[str, int]:    # 例：{"parent_deleted": 1, "child_deleted": 3}
        """按主键 id 删除指定行；先删子块再删父块，空列表直接跳过。

        Args:
            parent_ids: 要删除的父块行主键 id 列表（空列表则跳过父集合删除）
            child_ids: 要删除的子块行主键 id 列表（空列表则跳过子集合删除）

        Returns:
            {"parent_deleted": N, "child_deleted": M} — 两个集合各自删除的条数

        Raises:
            ConnectionError: Milvus 不可达
        """
        child_deleted = 0   # 初始化子块删除计数为 0（整数）；如果 child_ids 为空最后就返回 0
        parent_deleted = 0

        if child_ids: # child_ids 是非空列表才进入删除
            res = self.client.delete(   # 调 Milvus 删除接口，结果存进 res
                collection_name=Config.MILVUS_CHILD_COLLECTION,
                ids=list(child_ids),    # 传一份 list 副本给 Milvus 接口（接口要求 list；同步调用下复制只是防御性习惯）
            )
            # res 例 {"delete_count": 3, "cost": ...}
            child_deleted = _delete_count(res)  # 调用模块级辅助函数，从 res 取删除条数（dict 取 "delete_count"，历史版本列表取长度）

        if parent_ids:
            res = self.client.delete(
                collection_name=Config.MILVUS_PARENT_COLLECTION,
                ids=list(parent_ids),    # 要删的父块主键 id，例 [101]；同样复制成 list 传给接口
            )
            parent_deleted = _delete_count(res) # 取删除条数
        
        # 返回两个计数；调用方（indexer.py）失败时用它们做回滚，成功时用来删旧版本
        return {
            "parent_deleted": parent_deleted,
            "child_deleted": child_deleted
        }


    def check_document_exists(self, doc_path_name: str) -> bool:
        """检查文档是否已在 Milvus 中索引（用于去重判断）。

        Args:
            doc_path_name: MinIO object_key

        Returns:
            True 表示至少有一条向量记录属于该文档

        Raises:
            ValueError: doc_path_name 为空
        """
        # TODO(human): 1. 在 child_collection 中 query: filter=f'doc_path_name == "{doc_path_name}"'
        # 2. limit=1, output_fields=["id"]（只要 id，不传输大字段）
        # 3. 返回 len(results) > 0
        if not doc_path_name:
            raise ValueError("doc_path_name 为空")
        
        filter_expr = f'doc_path_name == "{doc_path_name}"'
        results = self.client.query(
            collection_name=Config.MILVUS_CHILD_COLLECTION,
            filter=filter_expr,
            output_fields=["id"],
            limit=1,
        )
        return len(results) > 0

    def get_indexed_doc_md5(self, doc_path_name: str) -> str | None:
        """按 object_key 查该文档已索引版本的 MD5（#24：由全量拉取改为单条查询）。

        旧实现 get_indexed_doc_md5s() 每次都要把 parent_chunks 全量读出来拼字典；
        灌库时只关心当前这一篇文档，带过滤条件查一条即可，耗时与文档数量无关。

        Args:
            doc_path_name: MinIO object_key（如 "documents/2026/12/笔记.md"）。

        Returns:
            该文档父块上的 doc_md5；文档未索引时返回 None。

        Raises:
            ValueError: doc_path_name 为空或空白（与 get_doc_row_ids 保持一致）。
            ConnectionError: Milvus 不可达（底层 query 抛出的异常向上透传）。
        """
        if not doc_path_name or not doc_path_name.strip():
            raise ValueError("doc_path_name 为空或空白")

        # json.dumps 给字符串加双引号并转义内部引号，生成合法的 Milvus 过滤表达式
        # 此刻值例：doc_path_name="documents/2026/12/笔记.md"
        #          → filter='doc_path_name == "documents/2026/12/笔记.md"'
        filter_expr = f"doc_path_name == {json.dumps(doc_path_name)}"
        # limit=1：同一文档所有父块的 doc_md5 相同，取任意一条即可
        results = self.client.query(
            collection_name=Config.MILVUS_PARENT_COLLECTION,
            filter=filter_expr,
            output_fields=["doc_md5"],
            limit=1,
        )
        # 此刻值例：未索引 → []；已索引 → [{"doc_md5": "abc123..."}]
        if not results:
            return None
        first = results[0]
        # 兼容 dict（MilvusClient 默认返回）和对象两种行结构
        return first.get("doc_md5") if isinstance(first, dict) else getattr(first, "doc_md5", None)

    # ═══════════════════════════════════════════════════════════════
    # 生命周期管理（参考 mildoc 的 flush/load/release 模式）
    # ═══════════════════════════════════════════════════════════════

    def flush(self) -> None:
        """强制刷盘 — 将内存中的未持久化数据写入磁盘。

        调用时机：索引完成后调用，确保 Milvus 数据不会因意外重启丢失。
        对两个 Collection 分别执行 flush。

        Raises:
            ConnectionError: Milvus 不可达
        """
        # TODO(human): self.client.flush([Config.MILVUS_PARENT_COLLECTION, Config.MILVUS_CHILD_COLLECTION])
        self.client.flush(Config.MILVUS_PARENT_COLLECTION)
        self.client.flush(Config.MILVUS_CHILD_COLLECTION)


        
    def load_collection(self) -> None:
        """将两个 Collection 加载到内存（搜索前必须加载）。

        调用时机：启动服务时、release 后需要搜索前。
        已加载时重复调用无害。

        Raises:
            ConnectionError: Milvus 不可达
        """
        # TODO(human): 对两个 Collection 分别 load_collection

        self.client.load_collection(Config.MILVUS_PARENT_COLLECTION)
        self.client.load_collection(Config.MILVUS_CHILD_COLLECTION)

    def release_collection(self) -> None:
        """释放 Collection 内存（省 ~200MB）。

        调用时机：索引完成后（日常聊天不需要 Milvus 驻留内存）。
        ECS 只有 3.5GB 内存，BGE 模型 + Milvus 同时驻留容易 OOM。

        Raises:
            ConnectionError: Milvus 不可达
        """
        # TODO(human): 对两个 Collection 分别 release_collection
        self.client.release_collection(Config.MILVUS_PARENT_COLLECTION)
        self.client.release_collection(Config.MILVUS_CHILD_COLLECTION)
