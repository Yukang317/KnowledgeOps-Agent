"""
检索召回 & RRF 排名回归测试 — 纯逻辑、不连外部服务、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/retrieval_recall_rrf_test.py

覆盖：
  1. vector_store.search 召回倍率：多个子块命中同一父块时，去重后仍能返回满 top_k 个父块
  2. vector_store.search 截断：去重后超过 top_k 时只返回 top_k 条
  3. vector_store.search 去重保高分：同一父块只保留分数最高的子块；limit 使用倍率且不超过上限
  4. rrf_fusion rank：同一文档的重复 chunk 不占名次，文档排名连续
  5. rrf_fusion 缺少 doc_id 的项不占名次
  6. rrf_fusion 双通道同名 object_key 正常融合（bm25_rank + vector_rank 都出现）
  7. BM25 以 object_key 为 doc_id 时与向量通道融合成功，unique_docs 按文档计数
  8. app.py 的 BM25 写入/增量/删除入口统一用 object_key（静态防回退）
  9. 同名更新时 BM25 先按 object_key 移除旧 chunk 再追加新 chunk
"""

import pathlib
import re

from rag.retrieval.bm25 import BM25Index
from rag.retrieval.rrf_fusion import RRFFusion
from rag.storage.vector_store import (
    MAX_SEARCH_LIMIT,
    RECALL_FACTOR,
    MilvusVectorStore,
)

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


class FakeMilvusClient:
    """只模拟 search() / query() 两个方法，按服务端行为用 limit 截断命中。"""

    def __init__(self, hits, parents):
        self.hits = hits                 # 子块命中，按分数降序
        self.parents = parents           # {parent_id: parent_content}
        self.last_limit = None           # 记录 search 收到的 limit，便于断言

    def search(self, **kwargs):
        self.last_limit = kwargs["limit"]
        # 模拟 Milvus：只返回前 limit 个命中
        return [self.hits[: kwargs["limit"]]]

    def query(self, **kwargs):
        # 简化：不打解析 filter，直接返回全部父块
        return [
            {"parent_id": pid, "content": content}
            for pid, content in self.parents.items()
        ]


def make_hit(child_id, parent_id, score):
    return {
        "id": abs(hash(child_id)) % 100000,
        "distance": score,
        "entity": {
            "child_id": child_id,
            "parent_id": parent_id,
            "content": f"{child_id} 子块文本",
            "doc_name": "笔记.md",
            "doc_path_name": "documents/2026/12/笔记.md",
            "doc_type": ".md",
        },
    }


def make_store(hits, parents):
    store = object.__new__(MilvusVectorStore)
    store.client = FakeMilvusClient(hits, parents)
    return store


# ── 1~3. vector_store.search 召回倍率 / 去重 / 截断 ────────────────────

print("1. 重复父块去重后仍返回满 top_k")
# 6 个子块命中：前 3 个都属于 pA，之后依次是 pB、pC、pD
hits = [
    make_hit("A_c1", "pA", 0.95),
    make_hit("A_c2", "pA", 0.94),
    make_hit("A_c3", "pA", 0.93),
    make_hit("B_c1", "pB", 0.80),
    make_hit("C_c1", "pC", 0.70),
    make_hit("D_c1", "pD", 0.60),
]
parents = {pid: f"{pid} 父块完整文本" for pid in ("pA", "pB", "pC", "pD")}
store = make_store(hits, parents)
out = store.search([0.1] * 4, top_k=2)
check("Milvus limit = top_k * RECALL_FACTOR", store.client.last_limit, 2 * RECALL_FACTOR)
check("返回 2 条父块（旧代码只能返回 1 条）", len(out), 2)
check("父块按最高子块分数排序", [r["parent_id"] for r in out], ["pA", "pB"])
check("pA 取到的是最高分子块 A_c1", out[0]["child_id"], "A_c1")
check("parent_content 正确回溯", out[0]["parent_content"], "pA 父块完整文本")

print("\n2. 去重后超过 top_k 时截断")
hits2 = [make_hit(f"c{i}", f"p{i}", 0.9 - i * 0.05) for i in range(6)]
parents2 = {f"p{i}": f"p{i} 内容" for i in range(6)}
store2 = make_store(hits2, parents2)
out2 = store2.search([0.1] * 4, top_k=2)
check("只返回 top_k 条", len(out2), 2)
check("返回分数最高的两个父块", [r["parent_id"] for r in out2], ["p0", "p1"])

print("\n3. 同一父块保留最高分子块 + limit 上限")
# 故意乱序，验证去重时按分数取最大而不是取第一条
hits3 = [
    make_hit("A_low", "pA", 0.70),
    make_hit("B_c1", "pB", 0.80),
    make_hit("A_high", "pA", 0.90),
]
store3 = make_store(hits3, {"pA": "父A", "pB": "父B"})
out3 = store3.search([0.1] * 4, top_k=2)
check("pA 保留最高分子块 A_high", out3[0]["child_id"], "A_high")
check("pA 排在最前", out3[0]["parent_id"], "pA")
check("pB 保留", out3[1]["parent_id"], "pB")

store3b = make_store(hits3, {"pA": "父A", "pB": "父B"})
store3b.search([0.1] * 4, top_k=100000)
check("top_k 过大时 limit 被 clamp 到 MAX_SEARCH_LIMIT", store3b.client.last_limit, MAX_SEARCH_LIMIT)

# ── 4~6. RRF rank 去重计数 -------------------------------------------------

print("\n4. 重复 chunk 不占名次")
fuser = RRFFusion(k=60)
bm25_dup = [
    {"doc_id": "dA", "score": 3.0, "text": "A1", "chunk_index": 0},
    {"doc_id": "dA", "score": 2.9, "text": "A2", "chunk_index": 1},
    {"doc_id": "dB", "score": 2.0, "text": "B1", "chunk_index": 2},
    {"doc_id": "dC", "score": 1.0, "text": "C1", "chunk_index": 3},
]
fused = fuser.fuse(bm25_dup, [], top_k=10)
by_id = {x["doc_id"]: x for x in fused}
check("dA 排第 1", by_id["dA"]["bm25_rank"], 1)
check("dB 排第 2（不被 dA 重复 chunk 挤到第 3）", by_id["dB"]["bm25_rank"], 2)
check("dC 排第 3", by_id["dC"]["bm25_rank"], 3)
check("融合结果条数 = 3 个文档", len(fused), 3)

print("\n5. 缺少 doc_id 的项不占名次")
rank_map = fuser._build_rank_map(
    [
        {"score": 9.0, "text": "没有 doc_id"},
        {"doc_id": "dA", "score": 8.0, "text": "A"},
        {"doc_id": "dB", "score": 7.0, "text": "B"},
    ],
    "doc_id",
)
check("dA 是第 1 名，不被缺 id 项顶到第 2", rank_map["dA"]["rank"], 1)
check("dB 是第 2 名", rank_map["dB"]["rank"], 2)

print("\n6. 双通道同名 doc_id 正常融合")
bm25_same = [
    {"doc_id": "documents/a.md", "score": 3.0, "text": "A 子块"},
    {"doc_id": "documents/b.md", "score": 2.0, "text": "B 子块"},
]
vec_same = [
    {
        "chunk_id": "b_c1", "doc_id": "documents/b.md", "score": 0.9,
        "text": "B 子块", "parent_text": "B 父块",
        "doc_name": "b.md", "doc_type": ".md",
    },
    {
        "chunk_id": "c_c1", "doc_id": "documents/c.md", "score": 0.8,
        "text": "C 子块", "parent_text": "C 父块",
        "doc_name": "c.md", "doc_type": ".md",
    },
]
fused_same = fuser.fuse(bm25_same, vec_same, top_k=5)
same_by_id = {x["doc_id"]: x for x in fused_same}
check("融合出 3 个文档", len(fused_same), 3)
check("b.md 两路都有名次", (same_by_id["documents/b.md"]["bm25_rank"], same_by_id["documents/b.md"]["vector_rank"]), (2, 1))
check("b.md 排第 1（两路加权最高）", fused_same[0]["doc_id"], "documents/b.md")
check("b.md 的 parent_text 来自向量通道", same_by_id["documents/b.md"]["parent_text"], "B 父块")
check("a.md 只有 bm25 名次", same_by_id["documents/a.md"]["vector_rank"], None)
check("a.md 的 parent_text 为 None", same_by_id["documents/a.md"]["parent_text"], None)

# ── 7. BM25 用 object_key 作 doc_id ────────────────────────────────────

print("\n7. BM25 以 object_key 为 doc_id 与向量通道融合")
bm25_idx = BM25Index(language="zh")
bm25_idx.build_index(
    [
        "DeepSeek API 的调用方式与参数说明",
        "Python 异步编程的事件循环",
        "Docker Compose 编排多容器",
        "FastAPI 路由与依赖注入",
    ],
    [
        "documents/2026/12/DeepSeek笔记.md",
        "documents/2026/12/DeepSeek笔记.md",
        "documents/2026/12/Docker笔记.md",
        "documents/2026/12/FastAPI笔记.md",
    ],
)
check("unique_docs 按文档数统计", bm25_idx.get_stats()["unique_docs"], 3)
bm25_res = bm25_idx.search("DeepSeek API", top_k=5)
check("BM25 返回的 doc_id 是 object_key", all(r["doc_id"].startswith("documents/") for r in bm25_res), True)
check("至少命中 DeepSeek 笔记", any(r["doc_id"] == "documents/2026/12/DeepSeek笔记.md" for r in bm25_res), True)
fused_mix = fuser.fuse(
    bm25_res,
    [{
        "chunk_id": "ds_c1", "doc_id": "documents/2026/12/DeepSeek笔记.md",
        "score": 0.9, "text": "DeepSeek API 的调用方式与参数说明",
        "parent_text": "DeepSeek 父块", "doc_name": "DeepSeek笔记",
        "doc_type": ".md",
    }],
    top_k=5,
)
ds_item = next(x for x in fused_mix if x["doc_id"] == "documents/2026/12/DeepSeek笔记.md")
check("两路按 object_key 融合为同一条", len(fused_mix), len({x["doc_id"] for x in bm25_res} | {"documents/2026/12/DeepSeek笔记.md"}))
check("DeepSeek 同时有 bm25_rank 与 vector_rank", ds_item["bm25_rank"] is not None and ds_item["vector_rank"] is not None, True)
check("parent_text 保留", ds_item["parent_text"], "DeepSeek 父块")

# ── 8. app.py 入口 doc_id 对齐（静态防回退）──────────────────────────────

print("\n8. app.py BM25 入口 doc_id 对齐（静态检查）")
app_src = (pathlib.Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
check(
    "初始化 build_index 使用 doc_path_name 作为 doc_id",
    bool(re.search(r'\[\s*c\[["\']doc_path_name["\']\]\s+for\s+c\s+in\s+all_chunks\s*\]', app_src)),
    True,
)
# 初始化 query_all 的 output_fields 应包含 doc_path_name
init_block = app_src[app_src.find("all_chunks = vs.query_all"): app_src.find("bm25.build_index")]
check(
    "初始化 query_all 拉取 doc_path_name",
    bool(re.search(r'output_fields\s*=\s*\[[^\]]*["\']doc_path_name["\'][^\]]*\]', init_block)),
    True,
)
check(
    "上传增量传 object_key 作为 doc_id",
    bool(re.search(r'\[\s*object_key\s*\]\s*\*\s*len\(\s*child_chunks\s*\)', app_src)),
    True,
)
check(
    "删除文档按 object_key 移除 BM25",
    bool(re.search(r'remove_by_doc_ids\(\s*\[\s*object_key\s*\]\s*\)', app_src)),
    True,
)

# ── 9. 同名更新时 BM25 先移除旧 chunk 再追加 ─────────────────────────────

print("\n9. 同名更新时 BM25 先移除旧 chunk 再追加")

import app as app_module  # 延迟导入：app 只建 FastAPI/OpenAI 客户端，不连外部服务

class FakeBM25:
    def __init__(self):
        self.calls = []

    def remove_by_doc_ids(self, doc_ids):
        self.calls.append(("remove", list(doc_ids)))
        return 1

    def add_chunks(self, chunks, doc_ids):
        self.calls.append(("add", list(doc_ids)))


class FakeVS:
    def __init__(self):
        self.last_kwargs = None

    def query_all(self, **kwargs):
        self.last_kwargs = kwargs
        return [{"child_id": "c1", "content": "版本二内容"}, {"child_id": "c2", "content": "版本二补充"}]


fake_vs = FakeVS()
fake_bm25 = FakeBM25()
from types import SimpleNamespace
fake_rag = SimpleNamespace(
    vector_retriever=SimpleNamespace(vector_store=fake_vs),
    bm25_index=fake_bm25,
)
old_rag = app_module._rag_service
app_module._rag_service = fake_rag
try:
    app_module._increment_bm25_for_document(
        "documents/2026/12/smoke_261222.md", "md5-v2", is_update=True
    )
finally:
    app_module._rag_service = old_rag
check("更新时先 remove 再 add", [c[0] for c in fake_bm25.calls], ["remove", "add"])
check("remove 用的是 object_key", fake_bm25.calls[0][1], ["documents/2026/12/smoke_261222.md"])
check("add 的新 chunk doc_id 也是 object_key", fake_bm25.calls[1][1], ["documents/2026/12/smoke_261222.md"] * 2)
check("查询条件带 doc_md5，只取新版本行", "doc_md5" in fake_vs.last_kwargs["filter_expr"] and "md5-v2" in fake_vs.last_kwargs["filter_expr"], True)

fake_bm25_new = FakeBM25()
app_module._rag_service = SimpleNamespace(
    vector_retriever=SimpleNamespace(vector_store=FakeVS()),
    bm25_index=fake_bm25_new,
)
try:
    app_module._increment_bm25_for_document("documents/2026/12/new.md", "md5-new", is_update=False)
finally:
    app_module._rag_service = old_rag
check("新文档不调用 remove，只 add", [c[0] for c in fake_bm25_new.calls], ["add"])

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
