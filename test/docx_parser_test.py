"""
第 8 项 DocxParser 临时文件后缀修复测试 — 纯本地、不连外部服务

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/docx_parser_test.py

覆盖：
  1. 传 ".docx" → 临时文件后缀是 .docx（不是 .tmp），写入字节与原文一致
  2. 成功解析后临时文件被清理
  3. markitdown 抛异常时临时文件仍被清理，异常原样抛出
  4. 不传 file_type → 默认用 .docx 后缀
  5. 传其他 Office 后缀（.xlsx）→ 临时文件保留该后缀
  6. 非法 file_type → 抛 ValueError，不创建临时文件、不调用 markitdown
  7. Coordinator 把 file_type 透传给解析器
  8. 真实 markitdown + 最小 .docx 端到端解析出文本
"""

import os
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

from rag.parser.coordinator import DocumentParserCoordinator
from rag.parser.docx_parser import DocxParser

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


def make_fake_markitdown(captured):
    """构造假的 markitdown 模块：记录 convert 收到的临时路径，不真的解析。"""

    class FakeResult:
        text_content = "# 假解析结果"

    class FakeMarkItDown:
        def convert(self, path):
            p = Path(path)
            captured["path"] = p
            captured["suffix"] = p.suffix
            captured["content"] = p.read_bytes()
            captured["exists_during_convert"] = p.exists()
            return FakeResult()

    mod = types.ModuleType("markitdown")
    mod.MarkItDown = FakeMarkItDown
    return mod


def make_failing_markitdown(captured):
    class FakeMarkItDown:
        def convert(self, path):
            p = Path(path)
            captured["path"] = p
            raise RuntimeError("markitdown boom")

    mod = types.ModuleType("markitdown")
    mod.MarkItDown = FakeMarkItDown
    return mod


def make_minimal_docx(text: str) -> bytes:
    """不依赖 python-docx，手工拼一个最小可解析的 .docx（zip 包）。"""
    content_types = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>'''
    rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>'''
    document = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>'''

    tmp = tempfile.NamedTemporaryFile(suffix=".docx", delete=False)
    tmp.close()
    try:
        with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", rels)
            z.writestr("word/document.xml", document)
        return Path(tmp.name).read_bytes()
    finally:
        os.unlink(tmp.name)


parser = DocxParser()

# 1 + 2. .docx 后缀 + 内容一致 + 解析后清理
captured = {}
fake_mod = make_fake_markitdown(captured)
with patch.dict(sys.modules, {"markitdown": fake_mod}):
    out = parser.parse(b"PK\x03\x04fake-docx-bytes", ".docx")
check("返回值来自 markitdown", out, "# 假解析结果")
check("临时文件后缀为 .docx", captured["suffix"], ".docx")
check("写入字节与入参一致", captured["content"], b"PK\x03\x04fake-docx-bytes")
check("convert 时临时文件存在", captured["exists_during_convert"], True)
check("解析结束后临时文件已清理", captured["path"].exists(), False)

# 3. convert 抛异常 → 清理且异常继续抛出
captured = {}
fake_mod = make_failing_markitdown(captured)
raised = None
with patch.dict(sys.modules, {"markitdown": fake_mod}):
    try:
        parser.parse(b"bad-bytes", ".docx")
    except RuntimeError as e:
        raised = str(e)
check("异常原样抛出", raised, "markitdown boom")
check("异常后临时文件已清理", captured["path"].exists(), False)

# 4. 不传 file_type → 默认 .docx
captured = {}
fake_mod = make_fake_markitdown(captured)
with patch.dict(sys.modules, {"markitdown": fake_mod}):
    parser.parse(b"no-type")
check("不传 file_type 默认 .docx", captured["suffix"], ".docx")

# 5. 其他 Office 后缀保留
captured = {}
fake_mod = make_fake_markitdown(captured)
with patch.dict(sys.modules, {"markitdown": fake_mod}):
    parser.parse(b"xlsx-bytes", ".xlsx")
check("支持类型保留 .xlsx 后缀", captured["suffix"], ".xlsx")

# 6. 非法 file_type → ValueError，在导入 markitdown 之前就拦截
called = {"convert": False}


class ShouldNotBeCalled:
    class MarkItDown:
        def convert(self, path):
            called["convert"] = True


bad_mod = types.ModuleType("markitdown")
bad_mod.MarkItDown = ShouldNotBeCalled.MarkItDown
raised = None
with patch.dict(sys.modules, {"markitdown": bad_mod}):
    try:
        parser.parse(b"whatever", ".txt")
    except ValueError as e:
        raised = str(e)
check("非法 file_type 抛 ValueError", raised is not None and ".txt" in raised, True)
check("非法 file_type 不调用 markitdown", called["convert"], False)

# 7. Coordinator 透传 file_type
coordinator = DocumentParserCoordinator()
captured_call = {}


def fake_parse(self, data, file_type=None):
    captured_call["data"] = data
    captured_call["file_type"] = file_type
    return "coordinator-ok"


with patch.object(DocxParser, "parse", fake_parse):
    out = coordinator.parse(b"zipdata", ".docx")
check("Coordinator 返回解析结果", out, "coordinator-ok")
check("Coordinator 透传 file_type", captured_call["file_type"], ".docx")

# 8. 真实 markitdown + 最小真实 .docx
docx_bytes = make_minimal_docx("测试 Word 文档内容 Hello Office")
real_out = parser.parse(docx_bytes, ".docx")
check("真实 markitdown 能解析 .docx", "测试 Word 文档内容 Hello Office" in real_out, True)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
