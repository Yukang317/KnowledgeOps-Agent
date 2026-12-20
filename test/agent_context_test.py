"""
阶段 7.2 上下文工程专项测试 — mock 覆盖预算分配 / 记忆摘要 / 历史压缩

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/agent_context_test.py

设计原则：
  - 不调真实 LLM、不连数据库 → 纯 mock，秒级跑完
  - 直接测试 context_budget / truncate_memory / apply_history_budget / load_context
  - 用 unittest.mock.patch 替换 model.invoke / db_load_messages / 文件读取

覆盖场景：
  1. get_context_budget task 模式三区之和 = total
  2. normalize_budget_mode 未知 intent → default
  3. select_recent_messages_within_budget 超预算裁剪
  4. truncate_memory 未超限原样返回
  5. truncate_memory 超限无 model → 硬裁剪兜底
  6. truncate_memory 超限有 mock LLM → 走摘要
  7. apply_history_budget 未超限全保留
  8. apply_history_budget 超限 + mock LLM → 前置摘要 SystemMessage
  9. load_context 全额注入历史 + 原文 MEMORY.md（读路径不调 LLM、不做预算裁剪）
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from unittest.mock import MagicMock, mock_open, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.context_budget import (
    get_context_budget,
    messages_char_count,
    normalize_budget_mode,
    select_recent_messages_within_budget,
)
from agent.nodes.load_context import apply_history_budget, load_context
from agent.nodes.memory_update import truncate_memory
from agent.state import StateField


@dataclass
class ContextTestCase:
    name: str
    description: str


@dataclass
class ContextTestResult:
    case: ContextTestCase
    passed: bool
    message: str


def build_mock_llm(content: str) -> MagicMock:
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content=content)
    return mock_llm


def build_long_messages(pairs: int, char_each: int = 100) -> list:
    msgs = []
    for _ in range(pairs):
        msgs.append(HumanMessage(content="u" * char_each))
        msgs.append(AIMessage(content="a" * char_each))
    return msgs


def run_context_test(case: ContextTestCase) -> ContextTestResult:
    name = case.name

    if name == "budget_task_mode":
        budget = get_context_budget("task")
        if budget.memory + budget.history + budget.tool != budget.total:
            return ContextTestResult(
                case, False, f"三区之和 {budget.memory + budget.history + budget.tool} != {budget.total}"
            )
        if budget.tool <= budget.history:
            return ContextTestResult(case, False, "task 模式 tool 应大于 history")
        return ContextTestResult(case, True, f"task budget: memory={budget.memory}, history={budget.history}, tool={budget.tool}")

    if name == "normalize_unknown_intent":
        mode = normalize_budget_mode("unknown_intent_xyz")
        if mode != "default":
            return ContextTestResult(case, False, f"期望 default，实际 {mode}")
        mode_task = normalize_budget_mode("task")
        if mode_task != "task":
            return ContextTestResult(case, False, f"期望 task，实际 {mode_task}")
        return ContextTestResult(case, True, "unknown→default, task→task")

    if name == "select_recent_within_budget":
        msgs = build_long_messages(10, 100)
        trimmed = select_recent_messages_within_budget(msgs, max_chars=350)
        if len(trimmed) >= len(msgs):
            return ContextTestResult(case, False, "应裁剪消息条数")
        if messages_char_count(trimmed) > 350 and len(trimmed) > 1:
            return ContextTestResult(case, False, f"字符数 {messages_char_count(trimmed)} 超 350")
        return ContextTestResult(case, True, f"{len(msgs)} 条 → {len(trimmed)} 条")

    if name == "truncate_under_limit":
        result = truncate_memory("# 用户画像\n\n短内容", max_chars=2000, model=None)
        if "短内容" not in result:
            return ContextTestResult(case, False, "未超限应保留原文")
        if "截断" in result:
            return ContextTestResult(case, False, "未超限不应截断")
        return ContextTestResult(case, True, "未超限原样返回")

    if name == "truncate_hard_fallback":
        long_text = "x" * 500
        result = truncate_memory(long_text, max_chars=100, model=None)
        if len(result) > 120:
            return ContextTestResult(case, False, f"硬裁剪后仍过长: {len(result)}")
        if "截断" not in result:
            return ContextTestResult(case, False, "应含截断提示")
        return ContextTestResult(case, True, f"硬裁剪至 {len(result)} 字符")

    if name == "truncate_llm_summarize":
        long_memory = "# 用户画像\n" + "- " + "在做项目 " * 80
        summarized = "## 当前焦点\n\n- 在做 personal_assistant 项目"
        mock_llm = build_mock_llm(summarized)
        with patch(
            "agent.nodes.memory_update.summarize_memory_with_llm",
            return_value=summarized + "\n",
        ):
            result = truncate_memory(long_memory, max_chars=200, model=mock_llm)
        if "personal_assistant" not in result:
            return ContextTestResult(case, False, "应使用 LLM 摘要结果")
        if len(result) > 250:
            return ContextTestResult(case, False, f"摘要后仍过长: {len(result)}")
        return ContextTestResult(case, True, "mock LLM 摘要生效")

    if name == "history_under_budget":
        msgs = build_long_messages(2, 50)
        out = apply_history_budget(msgs, history_budget=5000, model=None)
        if len(out) != len(msgs):
            return ContextTestResult(case, False, "未超限应全保留")
        return ContextTestResult(case, True, f"保留全部 {len(out)} 条")

    if name == "history_with_summary":
        msgs = build_long_messages(8, 150)
        mock_llm = build_mock_llm("用户讨论了 LangGraph 学习计划，助手给出了三步建议。")
        out = apply_history_budget(msgs, history_budget=600, model=mock_llm)
        if len(out) >= len(msgs):
            return ContextTestResult(case, False, "应裁剪历史")
        if not isinstance(out[0], SystemMessage):
            return ContextTestResult(case, False, "首条应为摘要 SystemMessage")
        if "此前对话摘要" not in out[0].content:
            return ContextTestResult(case, False, "摘要前缀缺失")
        if messages_char_count(out) > 650:
            return ContextTestResult(case, False, f"合并后超预算: {messages_char_count(out)}")
        return ContextTestResult(case, True, f"摘要+recent 共 {len(out)} 条")

    if name == "load_context_full_inject":
        # 120 条历史（超过旧 MAX_HISTORY_FETCH=100）→ 应全额返回
        fake_pg = []
        for i in range(60):
            fake_pg.append({"role": "user", "content": f"问题{i}"})
            fake_pg.append({"role": "assistant", "content": f"回答{i}"})
        fake_memory = "# 用户画像\n\n- 测试用户"
        state = {
            StateField.SESSION_ID: "ctx-test-session",
            StateField.INTENT: "task",
        }

        with patch("agent.nodes.load_context.db_load_messages", return_value=fake_pg), \
             patch("agent.nodes.load_context.os.path.exists", return_value=True), \
             patch("builtins.open", mock_open(read_data=fake_memory)), \
             patch("agent.nodes.load_context.invoke_llm") as mock_invoke, \
             patch("agent.nodes.load_context.apply_history_budget") as mock_hist, \
             patch("agent.nodes.memory_update.truncate_memory") as mock_truncate:
            result = load_context(state, model=build_mock_llm("unused"))

        if StateField.HISTORY_MESSAGES not in result:
            return ContextTestResult(case, False, "缺少 history_messages")
        if len(result[StateField.HISTORY_MESSAGES]) != 120:
            return ContextTestResult(
                case, False, f"应全额返回 120 条，实际 {len(result[StateField.HISTORY_MESSAGES])}"
            )
        if result[StateField.MEMORY_CONTEXT] != fake_memory:
            return ContextTestResult(case, False, f"MEMORY 应原样注入，实际 {result[StateField.MEMORY_CONTEXT]!r}")
        for name_, mock_ in (("invoke_llm", mock_invoke),
                             ("apply_history_budget", mock_hist),
                             ("truncate_memory", mock_truncate)):
            if mock_.called:
                return ContextTestResult(case, False, f"load_context 不应调用 {name_}")
        return ContextTestResult(case, True, "120 条历史全额 + MEMORY 原样，且未调 LLM/裁剪")

    return ContextTestResult(case, False, f"未知用例: {name}")


def print_report(results: list[ContextTestResult]) -> int:
    print("=" * 60)
    print("阶段 7.2 上下文工程 mock 测试")
    print("=" * 60)
    failed = 0
    for r in results:
        icon = "✅" if r.passed else "❌"
        print(f"{icon} {r.case.name}: {r.case.description}")
        print(f"   {r.message}")
        if not r.passed:
            failed += 1
    print("-" * 60)
    passed = len(results) - failed
    print(f"结果: {passed}/{len(results)} 通过")
    return failed


def main() -> int:
    cases = [
        ContextTestCase("budget_task_mode", "get_context_budget task 三区之和正确"),
        ContextTestCase("normalize_unknown_intent", "normalize_budget_mode 映射"),
        ContextTestCase("select_recent_within_budget", "历史消息字符预算裁剪"),
        ContextTestCase("truncate_under_limit", "truncate_memory 未超限"),
        ContextTestCase("truncate_hard_fallback", "truncate_memory 硬裁剪兜底"),
        ContextTestCase("truncate_llm_summarize", "truncate_memory mock LLM 摘要"),
        ContextTestCase("history_under_budget", "apply_history_budget 未超限"),
        ContextTestCase("history_with_summary", "apply_history_budget LLM 摘要+recent"),
        ContextTestCase("load_context_full_inject", "load_context 全额注入历史+MEMORY，不调 LLM"),
    ]
    results = [run_context_test(c) for c in cases]
    return 1 if print_report(results) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
