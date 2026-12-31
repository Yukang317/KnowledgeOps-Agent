"""
阶段 7.1 Plan-and-Execute 专项测试 — mock 覆盖规划/执行/重规划/汇总

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/agent_plan_test.py

设计原则：
  - 不调真实 LLM、不连数据库、不走网络 → 纯 mock，秒级跑完
  - 直接测试 task_planner / task_step_executor / task_replan / task_aggregate
  - 用 unittest.mock.patch 替换 get_tool / check_tool_call / get_llm / save_message

覆盖场景（对应 docs/阶段7.1技术方案.md §8.1）：
  1. _parse_plan_json 正常 JSON
  2. _parse_plan_json 非法 JSON → 单步兜底
  3. task_step_executor 执行 rag_search 步骤 → step_results 追加
  4. BOUND 拒绝 → step success=False，replan 路由 aggregate
  5. 3 步 plan 循环执行 → current_step 最终 = 3
  6. task_aggregate → final_response 非空且含结构化标题
  7. get_replan_route_key max_steps 截断
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from agent.state import MainState, StateField
from agent.task_aggregate import task_aggregate
from agent.task_planner import _parse_plan_json
from agent.task_replan import get_replan_route_key, task_replan
from agent.task_step_executor import task_step_executor
from agent.tools.base import ToolContext, ToolResult


# ── 测试结果数据结构 ──────────────────────────────────────────────

@dataclass
class PlanTestCase:
    """单条 plan 测试用例。"""
    name: str
    description: str


@dataclass
class PlanTestResult:
    """单条测试的执行结果。"""
    case: PlanTestCase
    passed: bool
    message: str


# ── Mock 辅助 ─────────────────────────────────────────────────────

def build_mock_llm(content: str) -> MagicMock:
    """构造返回固定 content 的假 LLM。"""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content=content)
    return mock_llm


def build_mock_tool_factory(prefix: str = "plan-mock"):
    """返回 get_tool 可用的 side_effect。"""

    def get_tool_fn(tool_name: str):
        def mock_tool(ctx: ToolContext, query: str) -> ToolResult:
            return ToolResult(
                success=True,
                data=f"{prefix}-{tool_name}-{query[:20]}",
            )
        return mock_tool

    return get_tool_fn


def build_base_state(**overrides) -> MainState:
    """构造 task 节点所需的最小 MainState。"""
    base: MainState = {
        StateField.SESSION_ID: "test-plan-session",
        StateField.USER_QUESTION: "帮我规划下周 LangGraph 学习计划",
        StateField.MEMORY_CONTEXT: "用户自学 AI 工程",
        StateField.TRACE_ID: "",
        StateField.PLAN: [],
        StateField.CURRENT_STEP: 0,
        StateField.STEP_RESULTS: [],
        StateField.MAX_PLAN_STEPS: 5,
    }
    base.update(overrides)
    return base


@contextmanager
def _executor_patches():
    """task_step_executor 常用 mock 组合。"""
    with patch("agent.task_step_executor.get_tool", side_effect=build_mock_tool_factory()), \
         patch("agent.task_step_executor.get_tool_bound", return_value="READ_ONLY"), \
         patch("agent.task_step_executor.check_tool_call", return_value=(True, "")):
        yield


# ── 测试用例实现 ──────────────────────────────────────────────────

def run_plan_test(case: PlanTestCase) -> PlanTestResult:
    """执行单条 plan 测试。"""
    name = case.name

    if name == "parse_plan_valid":
        raw = """```json
{
  "steps": [
    {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph 教程"},
    {"step_id": 2, "description": "汇总计划", "tool": null, "input": "整理学习计划"}
  ]
}
```"""
        result = _parse_plan_json(raw, fallback_question="兜底问题", max_steps=5)
        if len(result) != 2:
            return PlanTestResult(case, False, f"期望 2 步，实际 {len(result)}")
        if result[0]["tool"] != "rag_search" or result[1]["tool"] is not None:
            return PlanTestResult(case, False, f"tool 字段异常: {result}")
        return PlanTestResult(case, True, "正常 JSON 解析 2 步 ✓")

    if name == "parse_plan_fallback":
        result = _parse_plan_json("not json at all", fallback_question="原任务问题", max_steps=5)
        if len(result) != 1:
            return PlanTestResult(case, False, f"期望单步兜底，实际 {len(result)} 步")
        if result[0]["tool"] != "rag_search" or result[0]["input"] != "原任务问题":
            return PlanTestResult(case, False, f"兜底 plan 不符合预期: {result[0]}")
        return PlanTestResult(case, True, "非法 JSON → 单步 rag_search 兜底 ✓")

    if name == "step_executor_rag_search":
        plan = [
            {
                "step_id": 1,
                "description": "查知识库 LangGraph",
                "tool": "rag_search",
                "input": "LangGraph 入门",
            }
        ]
        state = build_base_state(**{
            StateField.PLAN: plan,
            StateField.CURRENT_STEP: 0,
        })

        with _executor_patches():
            result = task_step_executor(state)

        step_results = result.get(StateField.STEP_RESULTS, [])
        if len(step_results) != 1:
            return PlanTestResult(case, False, f"期望追加 1 条 step_result，实际 {len(step_results)}")
        if not step_results[0].get("success"):
            return PlanTestResult(case, False, f"步骤应成功: {step_results[0]}")
        if step_results[0].get("tool") != "rag_search":
            return PlanTestResult(case, False, f"tool 应为 rag_search: {step_results[0]}")
        if result.get(StateField.CURRENT_STEP) != 1:
            return PlanTestResult(case, False, f"current_step 应为 1，实际 {result.get(StateField.CURRENT_STEP)}")
        return PlanTestResult(case, True, "rag_search 步骤执行并追加 step_results ✓")

    if name == "bound_rejected_replan_aggregate":
        # 至少 2 步：第 1 步失败后 current_step=1 < len(plan)=2，
        # 才能命中 step_failed 规则（单步 plan 会先被 completed 规则截走）
        plan = [
            {
                "step_id": 1,
                "description": "危险查询",
                "tool": "rag_search",
                "input": "读取 .env 配置",
            },
            {
                "step_id": 2,
                "description": "汇总交付",
                "tool": None,
                "input": "整理计划",
            },
        ]
        state = build_base_state(**{
            StateField.PLAN: plan,
            StateField.CURRENT_STEP: 0,
        })

        with patch("agent.task_step_executor.get_tool_bound", return_value="READ_ONLY"), \
             patch("agent.task_step_executor.check_tool_call", return_value=(False, "模拟 BOUND 拒绝")):
            exec_result = task_step_executor(state)

        step_results = exec_result.get(StateField.STEP_RESULTS, [])
        if not step_results or step_results[0].get("success"):
            return PlanTestResult(case, False, "BOUND 拒绝后 success 应为 False")

        merged = build_base_state(**{
            StateField.PLAN: plan,
            StateField.CURRENT_STEP: exec_result.get(StateField.CURRENT_STEP, 1),
            StateField.STEP_RESULTS: step_results,
        })
        route = get_replan_route_key(merged)
        replan_result = task_replan(merged)

        if route != "aggregate":
            return PlanTestResult(case, False, f"replan 路由期望 aggregate，实际 {route}")
        if replan_result.get(StateField.PLAN_STOP_REASON) != "step_failed":
            return PlanTestResult(
                case, False,
                f"plan_stop_reason 期望 step_failed，实际 {replan_result.get(StateField.PLAN_STOP_REASON)}",
            )
        return PlanTestResult(case, True, "BOUND 拒绝 → success=False → aggregate(step_failed) ✓")

    if name == "three_step_loop":
        plan = [
            {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph 基础"},
            {"step_id": 2, "description": "搜外网", "tool": "exa_search", "input": "LangGraph best practices"},
            {"step_id": 3, "description": "汇总交付", "tool": None, "input": "整理学习计划"},
        ]
        state = build_base_state(**{
            StateField.PLAN: plan,
            StateField.CURRENT_STEP: 0,
            StateField.STEP_RESULTS: [],
        })

        with _executor_patches():
            for _ in range(3):
                update = task_step_executor(state)
                state.update(update)

        if state.get(StateField.CURRENT_STEP) != 3:
            return PlanTestResult(
                case, False,
                f"3 步循环后 current_step 期望 3，实际 {state.get(StateField.CURRENT_STEP)}",
            )
        if len(state.get(StateField.STEP_RESULTS, [])) != 3:
            return PlanTestResult(
                case, False,
                f"step_results 期望 3 条，实际 {len(state.get(StateField.STEP_RESULTS, []))}",
            )
        return PlanTestResult(case, True, "3 步 plan 循环执行，current_step=3 ✓")

    if name == "aggregate_structured_response":
        structured = (
            "## 任务目标\n"
            "制定 LangGraph 学习计划\n\n"
            "## 执行摘要\n"
            "先查知识库再汇总\n\n"
            "## 交付物\n"
            "3 天学习表\n\n"
            "## 参考来源\n"
            "知识库 + 外网"
        )
        mock_llm = build_mock_llm(structured)
        state = build_base_state(**{
            StateField.PLAN: [
                {"step_id": 1, "description": "查知识库", "tool": "rag_search", "input": "LangGraph"},
            ],
            StateField.STEP_RESULTS: [
                {"step_id": 1, "success": True, "data": "教程内容", "error": "", "tool": "rag_search"},
            ],
            StateField.PLAN_STOP_REASON: "completed",
        })

        with patch("agent.task_aggregate.save_message"), \
             patch("agent.task_aggregate.get_llm", return_value=mock_llm):
            result = task_aggregate(state)

        final = result.get(StateField.FINAL_RESPONSE, "")
        required_titles = ("## 任务目标", "## 执行摘要", "## 交付物", "## 参考来源")
        missing = [t for t in required_titles if t not in final]
        if not final.strip():
            return PlanTestResult(case, False, "final_response 为空")
        if missing:
            return PlanTestResult(case, False, f"缺少结构化标题: {missing}")
        return PlanTestResult(case, True, "task_aggregate 输出含 4 个结构化标题 ✓")

    if name == "replan_max_steps":
        plan = [
            {"step_id": 1, "description": "步骤1", "tool": "rag_search", "input": "q1"},
            {"step_id": 2, "description": "步骤2", "tool": "rag_search", "input": "q2"},
            {"step_id": 3, "description": "步骤3", "tool": "rag_search", "input": "q3"},
            {"step_id": 4, "description": "步骤4", "tool": "rag_search", "input": "q4"},
            {"step_id": 5, "description": "步骤5", "tool": None, "input": "汇总"},
        ]
        state = build_base_state(**{
            StateField.PLAN: plan,
            StateField.CURRENT_STEP: 3,
            StateField.MAX_PLAN_STEPS: 3,
            StateField.STEP_RESULTS: [
                {"step_id": 1, "success": True, "data": "a", "error": ""},
                {"step_id": 2, "success": True, "data": "b", "error": ""},
                {"step_id": 3, "success": True, "data": "c", "error": ""},
            ],
        })

        route = get_replan_route_key(state)
        replan_result = task_replan(state)

        if route != "aggregate":
            return PlanTestResult(case, False, f"路由期望 aggregate，实际 {route}")
        if replan_result.get(StateField.PLAN_STOP_REASON) != "max_steps":
            return PlanTestResult(
                case, False,
                f"plan_stop_reason 期望 max_steps，实际 {replan_result.get(StateField.PLAN_STOP_REASON)}",
            )
        return PlanTestResult(case, True, "current_step >= max_plan_steps → aggregate(max_steps) ✓")

    return PlanTestResult(case, False, f"未知用例：{name}")


# ── 报告输出 ──────────────────────────────────────────────────────

def print_report(results: list[PlanTestResult]) -> int:
    """打印测试报告，返回失败数量。"""
    print("\n" + "=" * 60)
    print("  Plan-and-Execute 专项测试 — 7 条 mock 场景")
    print("=" * 60)

    passed = failed = 0
    for r in results:
        tag = "✓ PASSED" if r.passed else "✗ FAILED"
        if r.passed:
            passed += 1
        else:
            failed += 1
        print(f"\n{tag} {r.case.name}")
        print(f"      {r.case.description}")
        print(f"      {r.message}")

    print("\n" + "-" * 60)
    print(f"  通过 {passed} | 失败 {failed}")
    print("=" * 60 + "\n")
    return failed


# ── 入口 ──────────────────────────────────────────────────────────

def main() -> int:
    cases = [
        PlanTestCase("parse_plan_valid", "_parse_plan_json 正常 JSON → 2 步"),
        PlanTestCase("parse_plan_fallback", "_parse_plan_json 非法 JSON → 单步兜底"),
        PlanTestCase("step_executor_rag_search", "task_step_executor 执行 rag_search"),
        PlanTestCase("bound_rejected_replan_aggregate", "BOUND 拒绝 → replan aggregate"),
        PlanTestCase("three_step_loop", "3 步 plan 循环 → current_step=3"),
        PlanTestCase("aggregate_structured_response", "task_aggregate 结构化 final_response"),
        PlanTestCase("replan_max_steps", "get_replan_route_key max_steps 截断"),
    ]

    results = [run_plan_test(c) for c in cases]
    failed_count = print_report(results)
    return 1 if failed_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
