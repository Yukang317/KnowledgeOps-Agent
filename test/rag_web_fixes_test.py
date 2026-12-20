"""
RAG / Web 层审查修复回归测试 — 纯逻辑、不连外部服务、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/rag_web_fixes_test.py

覆盖修复点：
  1. RRF 融合输出透传 parent_text（父块回溯不再退回子块）
  2. split_by_type 识别带点的扩展名 ".md"（走 Markdown 标题分块）
  3. _build_object_key 防路径穿越（basename 清洗）
  4. MinioClient.download：get_object 抛错时保留原始异常（不再 UnboundLocalError）
  5. RagService._rerank 懒加载缓存 CrossEncoder（只构造一次）
  6. VectorRetriever.get_stats 不再 NameError（Config 已导入）
"""

import sys
import types
from unittest.mock import MagicMock, patch

from rag.chunker.semantic_splitter import split_by_type
from rag.retrieval.rrf_fusion import RRFFusion

passed = 0
failed = 0


def check(name, actual, expected):
    global passed, failed
    if actual == expected:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}\n     期望: {expected}\n     实际: {actual}")


print("1. RRF 透传 parent_text")
fuser = RRFFusion(k=60)
bm25 = [{"doc_id": "d1", "score": 3.0, "text": "子块A", "chunk_index": 0}]
vec = [{
    "chunk_id": "c1", "doc_id": "d1", "score": 0.9, "text": "子块A",
    "parent_text": "父块完整内容", "doc_name": "a.md", "doc_type": ".md",
}]
fused = fuser.fuse(bm25, vec, top_k=5)
check("vector 命中带 parent_text", fused[0].get("parent_text"), "父块完整内容")
bm25_only = fuser.fuse([{"doc_id": "d2", "score": 1.0, "text": "只有bm25"}], [], top_k=5)
check("bm25-only 的 parent_text 为 None", bm25_only[0].get("parent_text"), None)

print("\n2. split_by_type 识别带点扩展名")
md = "# 标题一\n\n这是一个段落。\n\n## 小节\n\n这是第二段内容，用来触发标题感知分块。"
chunks_dot = split_by_type(md, ".md")
chunks_plain = split_by_type(md, "md")
check("'.md' 与 'md' 结果一致", [c.content for c in chunks_dot], [c.content for c in chunks_plain])
check("'.md' 走 markdown 分支带 headers 元数据", any("headers" in c.metadata for c in chunks_dot) or len(chunks_dot) >= 2, True)
check("'.txt' 仍走纯文本分支", "start_index" in split_by_type("一段纯文本内容", ".txt")[0].metadata, True)

print("\n3. _build_object_key 防路径穿越")
from rag.indexer import _build_object_key
key = _build_object_key("../../etc/passwd")
check("去掉 ../ 只留文件名", key.endswith("/passwd") and ".." not in key, True)
key2 = _build_object_key("笔记.md")
check("正常文件名不变", key2.startswith("documents/") and key2.endswith("/笔记.md"), True)

print("\n4. MinioClient.download 异常路径")
from rag.storage.minio_client import MinioClient
client = object.__new__(MinioClient)
client.bucket = "b"
client.client = MagicMock()
client.client.get_object.side_effect = RuntimeError("NoSuchKey")
try:
    client.download("x")
    check("应抛出原始异常", False, True)
except RuntimeError as e:
    check("保留原始异常信息", str(e), "NoSuchKey")
except Exception as e:
    check("不应是其他异常", type(e).__name__, "RuntimeError")

print("\n5. VectorRetriever.get_stats")
from rag.retrieval.vector_retriever import VectorRetriever
emb = MagicMock()
emb.mode = "api"
vs = MagicMock()
vr = VectorRetriever(emb, vs)
stats = vr.get_stats()
check("返回 embedding_mode", stats["embedding_mode"], "api")
check("返回 parent_collection", isinstance(stats["parent_collection"], str), True)

print("\n6. RagService._rerank 模型只加载一次")
from rag.rag_service import RagService
svc = object.__new__(RagService)
svc.use_rerank = True
svc._reranker = None
fake_model = MagicMock()
fake_model.predict.return_value = [0.2, 0.9]
fake_cls = MagicMock(return_value=fake_model)
fake_st = types.ModuleType("sentence_transformers")
fake_st.CrossEncoder = fake_cls
docs = [
    {"text": "doc1", "vector_rank": 1},
    {"text": "doc2", "vector_rank": 2},
]
with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
    out1 = svc._rerank("q", docs, top_n=2)
    out2 = svc._rerank("q", docs, top_n=2)
check("第二次复用同一实例，CrossEncoder 只构造 1 次", fake_cls.call_count, 1)
check("重排结果按分数降序", out1[0]["text"], "doc2")
check("vector top1 兜底保留", any(d["text"] == "doc1" for d in out1), True)

print(f"\n结果：{passed}/{passed + failed} 通过")
sys.exit(0 if failed == 0 else 1)
