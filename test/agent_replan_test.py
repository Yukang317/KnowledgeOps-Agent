"""
路线 B 第一切片 · task_replan（规则短路 + LLM 动态重规划）专项测试

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/agent_replan_test.py

风格同 test/agent_plan_test.py：独立脚本、不连库不走网络，LLM 全部 mock。
"""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock, patch

from agent.state import MainState, StateField
from agent.task_planner import task_planner
from agent.task_replan import get_replan_route_key, task_replan


# ── 辅助 ──────────────────────────────────────────────────────────

def build_state(**overrides) -> MainState:
    """构造 task_replan 测试所需的最小 MainState。"""
    base: MainState = {
        StateField.SESSION_ID: "test-replan-session",
        StateField.USER_QUESTION: "帮我调研 LangGraph 资料",
        StateField.MEMORY_CONTEXT: "用户自学 AI 工程",
        StateField.TRACE_ID: "",
        StateField.PLAN: [
            {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph"},
            {"step_id": 2, "description": "汇总交付", "tool": None, "input": "整理计划"},
        ],
        StateField.CURRENT_STEP: 1,
        StateField.STEP_RESULTS: [
            {"step_id": 1, "description": "查知识库", "tool": "rag_search",
             "success": True, "data": "一些结果", "error": ""},
        ],
        StateField.MAX_PLAN_STEPS: 5,
        StateField.PLAN_STOP_REASON: "",
    }
    base.update(overrides)
    return base


def make_llm(content: str) -> MagicMock:
    """构造返回固定 content 的假 LLM（task_planner 用）。"""
    return MagicMock(invoke=MagicMock(return_value=MagicMock(content=content)))


# ── 用例实现 ──────────────────────────────────────────────────────

def check_rule_completed() -> tuple[bool, str]:
    """规则 1：plan 已全部执行完 → completed，且不调 LLM。"""
    state = build_state(**{
        StateField.PLAN: [
            {"step_id": 1, "description": "步骤1", "tool": "rag_search", "input": "q1"},
            {"step_id": 2, "description": "步骤2", "tool": None, "input": "q2"},
        ],
        StateField.CURRENT_STEP: 2,
    })
    with patch("agent.task_replan.get_llm") as m_llm:
        result = task_replan(state)
        route = get_replan_route_key({**state, **result})
    if result.get(StateField.PLAN_STOP_REASON) != "completed":
        return False, f"期望 completed，实际 {result}"
    if route != "aggregate":
        return False, f"期望路由 aggregate，实际 {route}"
    if m_llm.call_count != 0:
        return False, f"规则短路不应调 get_llm，实际调用 {m_llm.call_count} 次"
    return True, "completed 规则命中，未调 LLM ✓"


def check_rule_max_steps() -> tuple[bool, str]:
    """规则 2：current_step >= max_plan_steps → max_steps，且不调 LLM。"""
    state = build_state(**{
        StateField.PLAN: [
            {"step_id": i, "description": f"步骤{i}", "tool": "rag_search", "input": f"q{i}"}
            for i in range(1, 6)
        ],
        StateField.CURRENT_STEP: 3,
        StateField.MAX_PLAN_STEPS: 3,
    })
    with patch("agent.task_replan.get_llm") as m_llm:
        result = task_replan(state)
        route = get_replan_route_key({**state, **result})
    if result.get(StateField.PLAN_STOP_REASON) != "max_steps":
        return False, f"期望 max_steps，实际 {result}"
    if route != "aggregate":
        return False, f"期望路由 aggregate，实际 {route}"
    if m_llm.call_count != 0:
        return False, f"规则短路不应调 get_llm，实际调用 {m_llm.call_count} 次"
    return True, "max_steps 规则命中，未调 LLM ✓"


def check_rule_step_failed() -> tuple[bool, str]:
    """规则 3：最近一步失败 → step_failed，且不调 LLM。"""
    state = build_state(**{
        StateField.CURRENT_STEP: 1,
        StateField.STEP_RESULTS: [
            {"step_id": 1, "description": "查知识库", "tool": "rag_search",
             "success": False, "data": "", "error": "BOUND 拒绝"},
        ],
    })
    with patch("agent.task_replan.get_llm") as m_llm:
        result = task_replan(state)
        route = get_replan_route_key({**state, **result})
    if result.get(StateField.PLAN_STOP_REASON) != "step_failed":
        return False, f"期望 step_failed，实际 {result}"
    if route != "aggregate":
        return False, f"期望路由 aggregate，实际 {route}"
    if m_llm.call_count != 0:
        return False, f"规则短路不应调 get_llm，实际调用 {m_llm.call_count} 次"
    return True, "step_failed 规则命中，未调 LLM ✓"


def check_planner_resets_stop_reason() -> tuple[bool, str]:
    """task_planner 每轮重置 plan_stop_reason=""，避免检查点残留上一轮停止原因。"""
    plan_json = json.dumps({"steps": [
        {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph"},
    ]}, ensure_ascii=False)
    state = build_state(**{
        StateField.PLAN: [],
        StateField.CURRENT_STEP: 0,
        StateField.STEP_RESULTS: [],
        StateField.PLAN_STOP_REASON: "completed",
    })
    with patch("agent.task_planner.get_llm", return_value=make_llm(plan_json)), \
         patch("agent.task_planner.invoke_llm", return_value=MagicMock(content=plan_json)):
        result = task_planner(state)
    if StateField.PLAN_STOP_REASON not in result:
        return False, f"返回 dict 缺少 PLAN_STOP_REASON 字段: {result.keys()}"
    if result[StateField.PLAN_STOP_REASON] != "":
        return False, f"期望重置为 ''，实际 {result[StateField.PLAN_STOP_REASON]!r}"
    return True, "task_planner 重置 plan_stop_reason='' ✓"


CASES = [
    ("rule_completed", check_rule_completed),
    ("rule_max_steps", check_rule_max_steps),
    ("rule_step_failed", check_rule_step_failed),
    ("planner_resets_stop_reason", check_planner_resets_stop_reason),
]


def main() -> int:
    print("=" * 60)
    print(f"  Replan 专项测试 — {len(CASES)} 条")
    print("=" * 60)
    failed = 0
    for name, fn in CASES:
        try:
            ok, msg = fn()
        except Exception as e:
            ok, msg = False, f"异常: {type(e).__name__}: {e}"
        tag = "✓ PASSED" if ok else "✗ FAILED"
        print(f"\n{tag} {name}\n      {msg}")
        if not ok:
            failed += 1
    print("\n" + "-" * 60)
    print(f"  通过 {len(CASES) - failed} | 失败 {failed}")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
