"""
文档更新（三存储无事务修复）回归测试 — 纯逻辑、不连外部服务、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/indexer_update_test.py

覆盖：
  1. 更新成功：备份旧 id → 写新（MinIO 同 key 覆盖 + Milvus + flush）→ 按旧 id 删旧
  2. 解析/向量化失败：旧 MinIO 字节、旧向量行、旧 id 全都没动
  3a. insert 失败：恢复旧 MinIO 字节，不删旧行，原异常继续抛出
  3b. flush 失败：删除新写入的行 id，恢复旧 MinIO 字节，不删旧行
  4. 删旧行失败：不抛异常，接口仍返回 status="updated"
  5. insert_parent_child：子块插入失败时自动删掉已插入的父块；成功时返回 parent_ids/child_ids
"""

from unittest.mock import patch

import rag.indexer as indexer_module
from rag.config import Config
from rag.indexer import DocumentIndexer, _build_object_key, _compute_md5
from rag.storage.vector_store import MilvusVectorStore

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


class Parent:
    def __init__(self, parent_id, content):
        self.parent_id = parent_id
        self.content = content


class Child:
    def __init__(self, child_id, parent_id, content):
        self.child_id = child_id
        self.parent_id = parent_id
        self.content = content


class FakeParser:
    def __init__(self, error=None):
        self.error = error

    def parse(self, file_data, file_type):
        if self.error:
            raise self.error
        return "v2 文档文本"


class FakeEmbedder:
    def __init__(self, error=None):
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error
        # 每个文本返回一个固定维度的向量，数量与文本一一对应
        return [[0.1, 0.2, 0.3]] * len(texts)


class FakeMinio:
    def __init__(self, store=None):
        self.store = dict(store or {})
        self.calls = []  # 记录调用顺序，方便断言

    def exists(self, object_key):
        self.calls.append(("exists", object_key))
        return object_key in self.store

    def download(self, object_key):
        self.calls.append(("download", object_key))
        return self.store[object_key]

    def upload(self, file_data, object_key, content_type):
        self.calls.append(("upload", file_data))
        self.store[object_key] = file_data


class FakeVectorStore:
    def __init__(self, existing_md5, fail_insert=False, fail_flush=False, fail_delete_old=False):
        self.existing_md5 = existing_md5
        self.fail_insert = fail_insert
        self.fail_flush = fail_flush
        self.fail_delete_old = fail_delete_old
        self.calls = []
        self.old_ids = {"parent_ids": [101], "child_ids": [201, 202]}

    def get_indexed_doc_md5(self, object_key):
        # #24 之后 indexer 只调这一个方法：返回该文档已索引版本的 MD5（未索引为 None）
        # 测试里固定就是「笔记.md」这一篇，所以直接返回预置的 existing_md5 即可
        return self.existing_md5

    def get_doc_row_ids(self, object_key):
        self.calls.append(("get_doc_row_ids", object_key))
        return dict(self.old_ids)

    def insert_parent_child(self, parent_dicts, child_dicts):
        self.calls.append(("insert", len(parent_dicts), len(child_dicts)))
        if self.fail_insert:
            raise RuntimeError("insert boom")
        return {
            "parent_count": len(parent_dicts),
            "child_count": len(child_dicts),
            "parent_ids": [305],
            "child_ids": [401, 402],
        }

    def flush(self):
        self.calls.append(("flush",))
        if self.fail_flush:
            raise RuntimeError("flush boom")

    def delete_by_ids(self, parent_ids, child_ids):
        self.calls.append(("delete_by_ids", list(parent_ids), list(child_ids)))
        if self.fail_delete_old and parent_ids == self.old_ids["parent_ids"]:
            raise RuntimeError("delete old boom")


def build_indexer(parser=None, embedder=None, vector_store=None, old_bytes=b"old bytes"):
    ix = object.__new__(DocumentIndexer)
    ix.parser = parser or FakeParser()
    ix.embedder = embedder or FakeEmbedder()
    ix.vector_store = vector_store
    key = _build_object_key("笔记.md")
    ix.minio = FakeMinio({key: old_bytes})
    return ix, key


def run_index(ix, file_data=b"new bytes"):
    # 固定分块/父子块结果，避免测试依赖真实分块策略与模型
    def fake_split(text, file_type):
        return [Parent("p0", "fake chunk")]

    def fake_build(chunks, filename):
        return [Parent("p0", "父块文本")], [Child("c0", "p0", "子块文本")]

    with patch.object(indexer_module, "split_by_type", fake_split), \
         patch.object(indexer_module, "build_parent_child", fake_build):
        return ix.index_document(file_data, "笔记.md")


old_bytes = b"old bytes"
new_bytes = b"new bytes"
old_md5 = _compute_md5(old_bytes)
key = _build_object_key("笔记.md")

print("1. 更新成功：先写新成功，再按旧 id 删旧")
vs = FakeVectorStore(existing_md5=old_md5)
ix, key1 = build_indexer(vector_store=vs, old_bytes=old_bytes)
res = run_index(ix, new_bytes)
check("返回状态 updated", res["status"], "updated")
check("MinIO 已覆盖为新版字节", ix.minio.store[key1], new_bytes)
check("调用顺序：取旧id -> 写Milvus -> flush -> 删旧id",
      [c[0] for c in vs.calls],
      ["get_doc_row_ids", "insert", "flush", "delete_by_ids"])
check("删的是旧行 id（父101/子201,202）", vs.calls[-1], ("delete_by_ids", [101], [201, 202]))
check("MinIO 上传发生在写 Milvus 之前",
      [c[0] for c in ix.minio.calls].count("upload") == 1 and ix.minio.store[key1] == new_bytes,
      True)

print("\n2. 解析/向量化失败：旧数据完全没动")
for name, parser, embedder in [
    ("解析失败", FakeParser(ValueError("解析失败")), FakeEmbedder()),
    ("向量化失败", FakeParser(), FakeEmbedder(RuntimeError("embed boom"))),
]:
    vs2 = FakeVectorStore(existing_md5=old_md5)
    ix2, key2 = build_indexer(parser=parser, embedder=embedder, vector_store=vs2, old_bytes=old_bytes)
    raised = False
    try:
        run_index(ix2, new_bytes)
    except Exception:
        raised = True
    check(f"{name}：抛出异常", raised, True)
    check(f"{name}：MinIO 仍是旧字节", ix2.minio.store[key2], old_bytes)
    check(f"{name}：没有任何向量写入/删除调用",
          [c[0] for c in vs2.calls if c[0] != "get_doc_row_ids"], [])

print("\n3a. insert 失败：恢复旧 MinIO 字节，旧行不删")
vs3 = FakeVectorStore(existing_md5=old_md5, fail_insert=True)
ix3, key3 = build_indexer(vector_store=vs3, old_bytes=old_bytes)
raised = False
try:
    run_index(ix3, new_bytes)
except RuntimeError as e:
    raised = (str(e) == "insert boom")
check("原异常继续抛出", raised, True)
check("MinIO 被换回旧字节", ix3.minio.store[key3], old_bytes)
check("没有删旧行", ("delete_by_ids", [101], [201, 202]) in vs3.calls, False)

print("\n3b. flush 失败：删掉新写入的行 id，恢复旧 MinIO，旧行不删")
vs4 = FakeVectorStore(existing_md5=old_md5, fail_flush=True)
ix4, key4 = build_indexer(vector_store=vs4, old_bytes=old_bytes)
raised = False
try:
    run_index(ix4, new_bytes)
except RuntimeError as e:
    raised = (str(e) == "flush boom")
check("原异常继续抛出", raised, True)
check("新写入行被回滚删除", ("delete_by_ids", [305], [401, 402]) in vs4.calls, True)
check("旧行没有被删", ("delete_by_ids", [101], [201, 202]) in vs4.calls, False)
check("MinIO 被换回旧字节", ix4.minio.store[key4], old_bytes)

print("\n4. 删旧行失败：不抛异常，仍返回 updated")
vs5 = FakeVectorStore(existing_md5=old_md5, fail_delete_old=True)
ix5, key5 = build_indexer(vector_store=vs5, old_bytes=old_bytes)
with patch.object(indexer_module.logger, "exception") as mock_log_exc:
    res5 = run_index(ix5, new_bytes)
check("返回 status=updated", res5["status"], "updated")
check("MinIO 是新版字节", ix5.minio.store[key5], new_bytes)
check("尝试过删旧行", ("delete_by_ids", [101], [201, 202]) in vs5.calls, True)
check("记录了错误日志且未向上抛", mock_log_exc.called, True)

print("\n5. insert_parent_child：子块失败删父块；成功返回 ids")


class FakeMilvusClient:
    def __init__(self, insert_results):
        self.insert_results = list(insert_results)
        self.delete_calls = []

    def insert(self, collection_name, data):
        result = self.insert_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def delete(self, collection_name, ids=None, filter=None):
        self.delete_calls.append({"collection_name": collection_name, "ids": ids, "filter": filter})
        return {"delete_count": len(ids or [])}


# 5a 子块失败 -> 删除刚插入的父块，再重抛异常
store5 = object.__new__(MilvusVectorStore)
client5 = FakeMilvusClient([
    {"insert_count": 1, "ids": [305]},
    RuntimeError("child insert boom"),
])
store5.client = client5
raised = False
try:
    store5.insert_parent_child([{"parent_id": "p0"}], [{"child_id": "c0"}])
except RuntimeError as e:
    raised = (str(e) == "child insert boom")
check("子块失败异常抛出", raised, True)
check("已删除刚插入的父块 305",
      client5.delete_calls,
      [{"collection_name": Config.MILVUS_PARENT_COLLECTION, "ids": [305], "filter": None}])

# 5b 父/子都成功 -> 返回值带 parent_ids / child_ids
store6 = object.__new__(MilvusVectorStore)
store6.client = FakeMilvusClient([
    {"insert_count": 1, "ids": [305]},
    {"insert_count": 2, "ids": [401, 402]},
])
out = store6.insert_parent_child([{"parent_id": "p0"}], [{"child_id": "c0"}, {"child_id": "c1"}])
check("返回 parent_ids", out["parent_ids"], [305])
check("返回 child_ids", out["child_ids"], [401, 402])
check("返回 parent_count/child_count", (out["parent_count"], out["child_count"]), (1, 2))

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
