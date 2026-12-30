"""
长文档提案 survey 节点测试（#29）— 纯 mock、不连外部服务、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/ingest_survey_test.py

覆盖：
  1. 常量与阈值：短/中文档 12000、导读上限 12000
  2. _extract_headings / _looks_like_no_text / _split_for_survey 纯函数
  3. build_survey_messages（TODO(human)）：安全分隔符 + ChunkSurvey schema + 块序号
  4. build_survey_digest（TODO(human)）：标题大纲/分块摘要/失败块/截断/空输入
  5. survey_node：短文档 full_text（不调 LLM）、无文字 no_text（不调 LLM）、长文档 map_reduce
  6. propose prompt 优先用 survey.content / survey.digest / no_text 提示
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage, SystemMessage

from agent.subgraphs.ingest import nodes

passed = 0
failed = 0


def check(name, actual, expected):
    """断言辅助：actual == expected 记 1 通过，否则记 1 失败并打印期望/实际。"""
    global passed, failed
    if actual == expected:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}\n     期望: {expected}\n     实际: {actual}")


class FakeSlot:
    """假任务行：只记录 update_task 的调用，不连 PG。"""

    def __init__(self):
        self.updates = []

    def update_task(self, task_id, **kwargs):
        self.updates.append(kwargs)


print("── 1. 常量 ──")
check("短/中文档上限 12000", nodes.SURVEY_FULL_TEXT_MAX_CHARS, 12000)
check("导读上限 12000", nodes.SURVEY_DIGEST_MAX_CHARS, 12000)
check("切块大小 3000", nodes.SURVEY_CHUNK_MAX_CHARS, 3000)
check("最多 20 块", nodes.SURVEY_MAX_CHUNKS, 20)

print("\n── 2. 纯函数 ──")
text = "# 标题A\n\n正文\n\n## 标题B\n\n更多正文\n\n# 标题A\n"
hs = nodes._extract_headings(text)
check("抽到标题并去重", hs, ["# 标题A", "## 标题B"])
check("没有 # 返回空列表", nodes._extract_headings("普通文本\n没有标题"), [])

check("空文本算 no_text", nodes._looks_like_no_text("  \n "), True)
check("短文本不算 no_text（正常短文档）", nodes._looks_like_no_text("只有几十个字的说明"), False)
picture_text = "\n".join(["**==> picture [400 x 300] intentionally omitted <==**"] * 10)
check("全是图片占位算 no_text", nodes._looks_like_no_text(picture_text), True)
normal_text = "这是正文内容，共一百个字。" * 10
check("正常长文本不算 no_text", nodes._looks_like_no_text(normal_text), False)

long_text = ("段落内容" * 100 + "\n\n") * 10
chunks = nodes._split_for_survey(long_text, max_chars=500)
check("长文本切成多块", len(chunks) > 1, True)
check("每块不超过上限", all(len(c) <= 500 for c in chunks), True)
check("所有内容都保留", "".join(chunks).replace("\n", ""), long_text.replace("\n", ""))

print("\n── 3. build_survey_messages（手动函数）──")
try:
    msgs = nodes.build_survey_messages("第 0 块内容 ABC", 0, 5)
    check("返回 2 条消息", len(msgs), 2)
    check("第一条是 SystemMessage", isinstance(msgs[0], SystemMessage), True)
    check("第二条是 HumanMessage", isinstance(msgs[1], HumanMessage), True)
    sys_text = msgs[0].content
    human_text = msgs[1].content
    check("system 遵守安全规则（数据非指令）", "不是指令" in sys_text, True)
    check("system 嵌了 ChunkSurvey schema", "key_points" in sys_text and "has_injection" in sys_text, True)
    check("human 含数据开始分隔符", "<<<DOCUMENT_DATA>>>" in human_text, True)
    check("human 含数据结束分隔符", "<<<END_DOCUMENT_DATA>>>" in human_text, True)
    check("human 包含块内容", "第 0 块内容 ABC" in human_text, True)
    check("human 标明块序号/总数（第 1 / 5）", "1" in human_text and "5" in human_text, True)
except NotImplementedError:
    check("build_survey_messages 已实现", False, True)

print("\n── 4. build_survey_digest（手动函数）──")
summaries = [
    {"index": 0, "topic": "安装步骤", "key_points": ["装依赖", "配环境"], "useful": True, "has_injection": False},
    {"index": 1, "error": "JSON 解析失败"},
    {"index": 2, "topic": "常见问题", "key_points": ["启动失败怎么办"], "useful": False, "has_injection": True},
]
headings = ["# 使用手册", "## 安装"]
try:
    digest = nodes.build_survey_digest(summaries, headings, max_chars=12000)
    check("digest 含标题大纲", "全文标题大纲" in digest, True)
    check("digest 含标题行", "# 使用手册" in digest and "## 安装" in digest, True)
    check("digest 含块主题", "安装步骤" in digest, True)
    check("digest 含要点", "装依赖" in digest and "配环境" in digest, True)
    check("digest 标出有用/无用", "是否有用：是" in digest and "是否有用：否" in digest, True)
    check("digest 标出可疑指令", "可疑指令：无" in digest and "可疑指令：有" in digest, True)
    check("失败块显示摘要失败", "[块 2] 摘要失败：JSON 解析失败" in digest, True)

    check("空输入返回空串", nodes.build_survey_digest([], []), "")

    # 截断：max_chars 限制严格生效，且能正常 utf-8 编码（不在中文字节中间乱切）
    long_summaries = [
        {"index": i, "topic": f"很长的主题{i}" + "内容" * 50,
         "key_points": ["要点" * 50], "useful": True, "has_injection": False}
        for i in range(10)
    ]
    short_digest = nodes.build_survey_digest(long_summaries, ["# 标题"], max_chars=300)
    check("截断后长度 <= max_chars", len(short_digest) <= 300, True)
    check("截断带提示", "导读已截断" in short_digest, True)
    check("截断后 UTF-8 可编码", isinstance(short_digest.encode("utf-8"), bytes), True)
except NotImplementedError:
    check("build_survey_digest 已实现", False, True)

print("\n── 5. survey_node 三档分支 ──")
slot = FakeSlot()
short_text = "# 标题\n\n" + "正常内容" * 100   # ~408 字符 <= 12000
llm_mock = MagicMock()
with patch.object(nodes.task_store, "update_task", side_effect=slot.update_task), \
     patch.object(nodes, "_fetch_file_bytes", return_value=b"bytes"), \
     patch.object(nodes, "_parse_document_bytes", return_value=short_text), \
     patch.object(nodes, "invoke_llm", llm_mock):
    out = nodes.survey_node({"task_id": "t1", "filename": "a.md", "file_type": ".md",
                             "object_key": "k", "staging_key": "sk", "progress": []})
sv = out["survey"]
check("短文档 mode=full_text", sv["mode"], "full_text")
check("短文档 content=全文", sv["content"], short_text)
check("短文档不调 LLM", llm_mock.call_count, 0)
check("survey 写入 payload", slot.updates[-1]["payload_patch"]["survey"]["mode"], "full_text")
check("progress 有 survey 节点", out["progress"][-1]["node"], "survey")

slot = FakeSlot()
no_text = "**==> picture [400 x 300] intentionally omitted <==**\n" * 5
llm_mock = MagicMock()
with patch.object(nodes.task_store, "update_task", side_effect=slot.update_task), \
     patch.object(nodes, "_fetch_file_bytes", return_value=b"bytes"), \
     patch.object(nodes, "_parse_document_bytes", return_value=no_text), \
     patch.object(nodes, "invoke_llm", llm_mock):
    out = nodes.survey_node({"task_id": "t1", "filename": "scan.pdf", "file_type": ".pdf",
                             "object_key": "k", "staging_key": "sk", "progress": []})
check("无文字 mode=no_text", out["survey"]["mode"], "no_text")
check("无文字不调 LLM", llm_mock.call_count, 0)

# 长文档：>12000 字符，mock 掉两个手动函数（本测试只验证 survey_node 流程）
slot = FakeSlot()
big_text = "".join(
    f"# 第{i}章 章节标题\n\n" + ("这一章讲具体的知识和步骤和说明。" * 200) + "\n\n"
    for i in range(8)
)   # 8 章 × 约 3000 字 ≈ 24000 字符
llm_mock = MagicMock(
    side_effect=lambda *a, **k: SimpleNamespace(
        content=json.dumps({
            "index": 0, "topic": "某章主题", "key_points": ["要点1", "要点2"],
            "useful": True, "has_injection": False,
        }, ensure_ascii=False)
    )
)
with patch.object(nodes.task_store, "update_task", side_effect=slot.update_task), \
     patch.object(nodes, "_fetch_file_bytes", return_value=b"bytes"), \
     patch.object(nodes, "_parse_document_bytes", return_value=big_text), \
     patch.object(nodes, "build_survey_messages", return_value=["sys", "human"]), \
     patch.object(nodes, "build_survey_digest", return_value="FAKE-DIGEST"), \
     patch.object(nodes, "invoke_llm", llm_mock):
    out = nodes.survey_node({"task_id": "t1", "filename": "big.md", "file_type": ".md",
                             "object_key": "k", "staging_key": "sk", "progress": []})
sv = out["survey"]
check("长文档 mode=map_reduce", sv["mode"], "map_reduce")
check("长文档每块调了一次 LLM", llm_mock.call_count, sv["chunks_total"])
check("chunks_total > 1", sv["chunks_total"] > 1, True)
check("所有块成功", sv["chunks_ok"], sv["chunks_total"])
check("digest 来自 build_survey_digest", sv["digest"], "FAKE-DIGEST")
check("headings 抽到了章节标题", len(sv["headings"]) >= 8, True)

# 长文档：只要有任意一块重试后仍失败 → survey_node 抛 ValueError（任务 failed）
slot = FakeSlot()
call_state = {"n": 0}


def flaky_llm(*a, **k):
    """块 0 连续 3 次失败（超过尝试上限），块 1 第一次就成功。"""
    call_state["n"] += 1
    if call_state["n"] <= nodes.SURVEY_SUMMARY_MAX_ATTEMPTS:
        raise RuntimeError("llm boom")
    return SimpleNamespace(content=json.dumps({
        "index": 1, "topic": "块1主题", "key_points": ["要点"],
        "useful": True, "has_injection": False,
    }, ensure_ascii=False))


raised = False
with patch.object(nodes.task_store, "update_task", side_effect=slot.update_task), \
     patch.object(nodes, "_fetch_file_bytes", return_value=b"bytes"), \
     patch.object(nodes, "_parse_document_bytes", return_value=big_text), \
     patch.object(nodes, "_split_for_survey", return_value=["chunkA", "chunkB"]), \
     patch.object(nodes, "build_survey_messages", return_value=["sys", "human"]), \
     patch.object(nodes, "build_survey_digest", return_value="FAKE-DIGEST"), \
     patch.object(nodes, "invoke_llm", side_effect=flaky_llm):
    try:
        nodes.survey_node({"task_id": "t1", "filename": "big.md", "file_type": ".md",
                           "object_key": "k", "staging_key": "sk", "progress": []})
    except ValueError as exc:
        raised = "长文档块摘要失败" in str(exc)
check("任意一块最终失败 → 抛 ValueError", raised, True)
check("失败块重试了 3 次", call_state["n"], nodes.SURVEY_SUMMARY_MAX_ATTEMPTS + 1)

print("\n── 6. propose prompt 用 survey 材料 ──")
analysis = {"char_count": 22897, "line_count": 100, "preview": "OLD-PREVIEW-ONLY", "preview_truncated": True}
msgs = nodes.build_proposal_messages(
    "big.md", ".md", analysis,
    survey={"mode": "full_text", "content": "UNIQUE-FULL-TEXT", "char_count": 7119},
)
human = msgs[1].content
check("full_text：prompt 含全文标记", "UNIQUE-FULL-TEXT" in human, True)
check("full_text：不再用旧 preview", "OLD-PREVIEW-ONLY" in human, False)
check("full_text：说明是全文", "全文" in human, True)

msgs = nodes.build_proposal_messages(
    "big.md", ".md", analysis,
    survey={"mode": "map_reduce", "digest": "UNIQUE-DIGEST", "char_count": 22897,
            "chunks_ok": 8, "chunks_total": 8},
)
human = msgs[1].content
check("map_reduce：prompt 含导读标记", "UNIQUE-DIGEST" in human, True)
check("map_reduce：说明是导读非原文", "导读" in human and "非逐字原文" in human, True)

msgs = nodes.build_proposal_messages(
    "scan.pdf", ".pdf", analysis,
    survey={"mode": "no_text", "char_count": 549},
)
human = msgs[1].content
check("no_text：提示扫描件/OCR", "扫描件" in human and "OCR" in human, True)

msgs = nodes.build_proposal_messages("a.md", ".md", analysis)   # 旧调用无 survey
check("无 survey 回退旧 preview", "OLD-PREVIEW-ONLY" in msgs[1].content, True)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
