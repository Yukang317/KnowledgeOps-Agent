"""
Web 层上传/删除接口回归测试 — TestClient + mock，不依赖 Milvus/MinIO/PG

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/app_upload_test.py

覆盖：
  1. 空文件 → 400（可读 detail）
  2. 超大文件 → 413
  3. 不支持的文件类型（indexer 抛 ValueError）→ 400 而不是 500
  4. 正常上传 → 200，db.save_document 收到正确参数
  5. 内容相同跳过（skipped）→ 不写 db
  6. 删除接口 → 走 _delete_document_sync 返回删除计数
"""

import io
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)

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


print("1. 空文件 → 400")
r = client.post("/api/documents/upload", files={"file": ("a.md", b"", "text/markdown")})
check("状态码 400", r.status_code, 400)
check("detail 指明空文件", "空" in r.json()["detail"], True)

print("\n2. 超大文件 → 413")
with patch.object(app_module.Config, "MAX_FILE_SIZE", 5):
    r = client.post("/api/documents/upload", files={"file": ("a.md", b"1234567890", "text/markdown")})
check("状态码 413", r.status_code, 413)
check("detail 提示大小上限", "最大支持" in r.json()["detail"], True)

print("\n3. 不支持的文件类型 → 400")
fake_idx = MagicMock()
fake_idx.index_document.side_effect = ValueError("文件类型 .exe 不支持")
with patch.object(app_module, "get_indexer", return_value=fake_idx):
    r = client.post("/api/documents/upload", files={"file": ("a.exe", b"abc", "application/octet-stream")})
check("状态码 400", r.status_code, 400)
check("detail 透传原因", "不支持" in r.json()["detail"], True)

print("\n4. 正常上传 → 200 且写 db")
fake_idx = MagicMock()
fake_idx.index_document.return_value = {
    "status": "new", "object_key": "documents/2026/12/a.md", "file_md5": "md5x",
    "file_type": ".md", "parent_count": 2, "child_count": 5, "message": "ok",
}
with patch.object(app_module, "get_indexer", return_value=fake_idx), \
     patch.object(app_module.db, "save_document", return_value=42) as save_mock, \
     patch.object(app_module, "_rag_service", None):
    r = client.post("/api/documents/upload", files={"file": ("a.md", b"hello", "text/markdown")})
body = r.json()
check("状态码 200", r.status_code, 200)
check("返回 db id", body.get("id"), 42)
check("返回 child_count", body.get("child_count"), 5)
check("save_document 被调用一次", save_mock.call_count, 1)
check("object_key 参数正确", save_mock.call_args[0][3], "documents/2026/12/a.md")

print("\n5. 内容相同跳过 → 不写 db")
fake_idx2 = MagicMock()
fake_idx2.index_document.return_value = {"status": "skipped", "object_key": "documents/2026/12/a.md", "message": "存在"}
with patch.object(app_module, "get_indexer", return_value=fake_idx2), \
     patch.object(app_module.db, "save_document", return_value=1) as save_mock2:
    r = client.post("/api/documents/upload", files={"file": ("a.md", b"hello", "text/markdown")})
check("状态码 200", r.status_code, 200)
check("status=skipped", r.json().get("status"), "skipped")
check("save_document 未被调用", save_mock2.call_count, 0)

print("\n6. 删除接口")
fake_idx3 = MagicMock()
fake_idx3.delete_document.return_value = {"minio_deleted": 1, "parent_deleted": 2, "child_deleted": 5}
with patch.object(app_module, "get_indexer", return_value=fake_idx3), \
     patch.object(app_module, "_rag_service", None), \
     patch.object(app_module.db, "delete_document_by_key", return_value=True):
    r = client.delete("/api/documents/documents/2026/12/a.md")
body = r.json()
check("状态码 200", r.status_code, 200)
check("ok=True", body.get("ok"), True)
check("parent_deleted 透传", body.get("parent_deleted"), 2)
check("db_deleted 透传", body.get("db_deleted"), True)

print(f"\n结果：{passed}/{passed + failed} 通过")
sys.exit(0 if failed == 0 else 1)
