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


# ── Task 2：LLM 动态重规划（mock invoke_llm）────────────────────

def _run_with_llm(state: MainState, content: str | None = None, exc: Exception | None = None,
                  trace_mock=None):
    """patch get_llm / invoke_llm 后调 task_replan，返回 (result, invoke_mock, get_llm_mock)。"""
    patches = [
        patch("agent.task_replan.get_llm", return_value=MagicMock()),
        patch("agent.task_replan.invoke_llm", side_effect=exc) if exc is not None
        else patch("agent.task_replan.invoke_llm", return_value=MagicMock(content=content)),
        patch("agent.task_replan.trace_plan_replanned") if trace_mock is None else
        patch("agent.task_replan.trace_plan_replanned", trace_mock),
    ]
    with patches[0] as m_get_llm, patches[1] as m_invoke, patches[2]:
        result = task_replan(state)
    return result, m_invoke, m_get_llm


def check_llm_rewrite_remaining() -> tuple[bool, str]:
    """continue + LLM 返回改写剩余 → 前缀冻结、拼新剩余、step_id 重编号、LLM 只调 1 次。"""
    plan = [
        {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph 入门"},
        {"step_id": 2, "description": "搜外网", "tool": "exa_search", "input": "old q"},
        {"step_id": 3, "description": "汇总", "tool": None, "input": "整理"},
    ]
    state = build_state(**{StateField.PLAN: plan, StateField.CURRENT_STEP: 1})
    content = json.dumps({
        "action": "continue",
        "remaining_steps": [
            {"description": "换关键词重搜", "tool": "rag_search", "input": "LangGraph checkpoint"},
            {"description": "汇总交付", "tool": None, "input": "整理计划"},
        ],
        "reason": "原结果不相关",
    }, ensure_ascii=False)
    result, m_invoke, _ = _run_with_llm(state, content=content)
    new_plan = result.get(StateField.PLAN)
    if not new_plan or len(new_plan) != 3:
        return False, f"期望新 plan 3 步，实际 {new_plan}"
    if new_plan[0]["description"] != "查知识库" or new_plan[0]["tool"] != "rag_search":
        return False, f"已执行前缀被改动: {new_plan[0]}"
    if new_plan[1]["description"] != "换关键词重搜" or new_plan[2]["tool"] is not None:
        return False, f"新剩余不对: {new_plan[1:]}"
    if [s["step_id"] for s in new_plan] != [1, 2, 3]:
        return False, f"step_id 未重编号 1..3: {[s['step_id'] for s in new_plan]}"
    if m_invoke.call_count != 1:
        return False, f"期望 invoke_llm 调 1 次，实际 {m_invoke.call_count}"
    return True, "改写剩余成功：前缀冻结 + 重编号 + 只调 1 次 LLM ✓"


def check_llm_rewrite_budget_ok() -> tuple[bool, str]:
    """剩余条数正好等于剩余预算（max_steps-current_step=4）→ 合法，新 plan 长度 5。"""
    plan = [
        {"step_id": i, "description": f"步骤{i}", "tool": "rag_search", "input": f"q{i}"}
        for i in range(1, 5)
    ]
    state = build_state(**{StateField.PLAN: plan, StateField.CURRENT_STEP: 1,
                           StateField.MAX_PLAN_STEPS: 5})
    remaining = [
        {"description": f"新步骤{i}", "tool": "rag_search", "input": f"nq{i}"}
        for i in range(1, 5)
    ]
    content = json.dumps({"action": "continue", "remaining_steps": remaining, "reason": "改"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    new_plan = result.get(StateField.PLAN) or []
    if len(new_plan) != 5:
        return False, f"期望新 plan 5 步（1 前缀 + 4 新），实际 {len(new_plan)}"
    return True, "等于剩余预算的 4 条剩余合法 ✓"


def check_llm_too_many_steps_fallback() -> tuple[bool, str]:
    """剩余条数超过剩余预算（5 > 4）→ 回退 {}，旧 plan 不变。"""
    plan = [
        {"step_id": i, "description": f"步骤{i}", "tool": "rag_search", "input": f"q{i}"}
        for i in range(1, 5)
    ]
    state = build_state(**{StateField.PLAN: plan, StateField.CURRENT_STEP: 1,
                           StateField.MAX_PLAN_STEPS: 5})
    remaining = [
        {"description": f"新{i}", "tool": "rag_search", "input": f"n{i}"} for i in range(1, 6)
    ]
    content = json.dumps({"action": "continue", "remaining_steps": remaining, "reason": "超预算"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result != {}:
        return False, f"期望回退返回 {{}}，实际 {result}"
    return True, "超剩余预算 → 整份回退（不静默截断）✓"


def check_llm_stop() -> tuple[bool, str]:
    """action=stop → 写 replan_stop，路由键给 aggregate。"""
    state = build_state(**{StateField.CURRENT_STEP: 1})
    content = json.dumps({"action": "stop", "remaining_steps": [], "reason": "信息已够"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result.get(StateField.PLAN_STOP_REASON) != "replan_stop":
        return False, f"期望 replan_stop，实际 {result}"
    route = get_replan_route_key({**state, **result})
    if route != "aggregate":
        return False, f"路由键期望 aggregate，实际 {route}"
    return True, "action=stop → replan_stop → aggregate ✓"


def check_llm_keep_same() -> tuple[bool, str]:
    """LLM 原样返回旧剩余 → plan 等价、继续。"""
    plan = [
        {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph"},
        {"step_id": 2, "description": "汇总交付", "tool": None, "input": "整理"},
    ]
    state = build_state(**{StateField.PLAN: plan, StateField.CURRENT_STEP: 1})
    content = json.dumps({"action": "continue", "remaining_steps": [
        {"description": "汇总交付", "tool": None, "input": "整理"},
    ], "reason": "无需调整"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    new_plan = result.get(StateField.PLAN) or []
    if len(new_plan) != 2 or new_plan[1]["description"] != "汇总交付" or new_plan[1]["tool"] is not None:
        return False, f"原样保持不对: {new_plan}"
    if [s["step_id"] for s in new_plan] != [1, 2]:
        return False, f"step_id 应 1,2: {[s['step_id'] for s in new_plan]}"
    route = get_replan_route_key({**state, **result})
    if route != "continue":
        return False, f"期望路由 continue，实际 {route}"
    return True, "LLM 不改 → plan 等价继续 ✓"


def check_llm_bad_json_fallback() -> tuple[bool, str]:
    """非 JSON → 回退 {}。"""
    state = build_state()
    result, _, _ = _run_with_llm(state, content="not json at all")
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "非法 JSON 回退 ✓"


def check_llm_bad_action_fallback() -> tuple[bool, str]:
    """action 非法 → 回退 {}。"""
    state = build_state()
    content = json.dumps({"action": "other", "remaining_steps": [
        {"description": "x", "tool": "rag_search", "input": "x"}], "reason": "?"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "非法 action 回退 ✓"


def check_llm_continue_empty_fallback() -> tuple[bool, str]:
    """action=continue 但 remaining_steps 为空 → 矛盾输出，回退 {}。"""
    state = build_state()
    content = json.dumps({"action": "continue", "remaining_steps": [], "reason": "?"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "continue + 空剩余 → 回退 ✓"


def check_llm_unknown_tool_fallback() -> tuple[bool, str]:
    """工具名不在注册表（LLM 编造 google_search）→ 整份回退 {}。"""
    state = build_state()
    content = json.dumps({"action": "continue", "remaining_steps": [
        {"description": "搜网页", "tool": "google_search", "input": "LangGraph"}], "reason": "?"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "未知工具名 → 整份回退 ✓"


def check_llm_invalid_step_fallback() -> tuple[bool, str]:
    """_normalize_step 清洗后为空（description/input 全空）→ 回退 {}。"""
    state = build_state()
    content = json.dumps({"action": "continue", "remaining_steps": [
        {"description": "", "input": "", "tool": None}], "reason": "?"}, ensure_ascii=False)
    result, _, _ = _run_with_llm(state, content=content)
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "清洗后空步骤 → 回退 ✓"


def check_llm_exception_fallback() -> tuple[bool, str]:
    """invoke_llm 抛异常 → 回退 {}，旧 plan 不变。"""
    state = build_state()
    result, _, _ = _run_with_llm(state, exc=RuntimeError("timeout"))
    if result != {}:
        return False, f"期望回退 {{}}，实际 {result}"
    return True, "LLM 异常 → 回退 ✓"


def check_route_key_pure_no_llm() -> tuple[bool, str]:
    """路由键只读 state：plan_stop_reason=replan_stop → aggregate，不调 LLM。"""
    state = build_state(**{StateField.PLAN_STOP_REASON: "replan_stop"})
    with patch("agent.task_replan.get_llm") as m_llm, \
         patch("agent.task_replan.invoke_llm") as m_inv:
        route = get_replan_route_key(state)
        if route != "aggregate":
            return False, f"期望 aggregate，实际 {route}"
        if m_llm.call_count or m_inv.call_count:
            return False, "路由键不应调 LLM"
    return True, "路由键纯函数：replan_stop → aggregate，未调 LLM ✓"


def check_fallback_route_still_continue() -> tuple[bool, str]:
    """回退后 state 不变 → 路由键仍返回 continue（旧计划继续，不会卡死/误汇总）。"""
    state = build_state()
    result, _, _ = _run_with_llm(state, content="garbage")
    merged = {**state, **result}
    route = get_replan_route_key(merged)
    if route != "continue":
        return False, f"期望 continue，实际 {route}"
    return True, "回退后路由键仍 continue ✓"


def check_trace_event_written() -> tuple[bool, str]:
    """有 trace_id 时写 1 条 trace_plan_replanned（stop 路径）。"""
    state = build_state(**{StateField.TRACE_ID: "t-1"})
    content = json.dumps({"action": "stop", "remaining_steps": [], "reason": "够了"}, ensure_ascii=False)
    with patch("agent.task_replan.trace_plan_replanned") as m_trace:
        result, _, _ = _run_with_llm(state, content=content, trace_mock=m_trace)
    if m_trace.call_count != 1:
        return False, f"期望 trace 1 条，实际 {m_trace.call_count}"
    if m_trace.call_args.kwargs.get("action") != "stop":
        return False, f"trace action 不对: {m_trace.call_args}"
    return True, "trace_plan_replanned 写入 1 条 ✓"


CASES = [
    ("rule_completed", check_rule_completed),
    ("rule_max_steps", check_rule_max_steps),
    ("rule_step_failed", check_rule_step_failed),
    ("planner_resets_stop_reason", check_planner_resets_stop_reason),
    ("llm_rewrite_remaining", check_llm_rewrite_remaining),
    ("llm_rewrite_budget_ok", check_llm_rewrite_budget_ok),
    ("llm_too_many_steps_fallback", check_llm_too_many_steps_fallback),
    ("llm_stop", check_llm_stop),
    ("llm_keep_same", check_llm_keep_same),
    ("llm_bad_json_fallback", check_llm_bad_json_fallback),
    ("llm_bad_action_fallback", check_llm_bad_action_fallback),
    ("llm_continue_empty_fallback", check_llm_continue_empty_fallback),
    ("llm_unknown_tool_fallback", check_llm_unknown_tool_fallback),
    ("llm_invalid_step_fallback", check_llm_invalid_step_fallback),
    ("llm_exception_fallback", check_llm_exception_fallback),
    ("route_key_pure_no_llm", check_route_key_pure_no_llm),
    ("fallback_route_still_continue", check_fallback_route_still_continue),
    ("trace_event_written", check_trace_event_written),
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
