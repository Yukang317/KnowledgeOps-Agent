"""
任务规划 - Phase 1 单步执行节点

职责：
  取 plan[current_step] → BOUND 安检 → 调工具 → 追加 step_results → current_step += 1

数据流位置：
  task_planner → 【本节点】 ⇄ task_replan ⇄ task_aggregate
"""

from langchain_core.runnables import RunnableConfig
import logging
import time

from agent.bound import check_tool_call
from agent.state import MainState, StateField
from agent.tools.base import ToolContext, ToolResult
from agent.tools.registry import get_tool, get_tool_bound
from agent.trace import trace_plan_step_execute

logger = logging.getLogger(__name__)

# 每个工具的能力分类与动作描述统一由 agent/bound.py 定义

# tool=null 的步骤：不调用工具，留给 task_aggregate 汇总。（内容整合步骤 —— 延后至汇总环节统一处理）
SYNTHESIS_DEFERRED_MSG = "(synthesis step — deferred to aggregate)"


# ── 1. 单步执行（含 BOUND 安检）──────────────────────────────

def _execute_single_step(
    step: dict,
    session_id: str,
) -> dict:
    """执行 plan 中的单个步骤，返回标准 step_result_dict

    复用 inspire_diverge._run_single_search 的安检模式：
    get_tool_bound → check_tool_call（能力白名单 + 入参路径检查）→ get_tool → 执行

    Args:
        step: 标准 step dict（step_id, description, tool, input）
        session_id: 会话 ID，传给 ToolContext

    Returns:
        step_result_dict: {step_id, description, tool, success, data, error}
    """
    step_id = step.get("step_id", 0)
    description = step.get("description", "")
    tool_name = step.get("tool")
    step_input = step.get("input", "")

    # tool=null → 汇总步骤，跳过工具调用
    if not tool_name:
        return {
            "step_id": step_id,
            "description": description,
            "tool": None,
            "success": True,
            "data": SYNTHESIS_DEFERRED_MSG,
            "error": "",
        }

    ctx = ToolContext(session_id=session_id)

    try:
        # ① BOUND 安检（和 tool_execute / inspire_diverge 共用同一个入口）
        bound_category = get_tool_bound(tool_name)   # 注册表声明的真实能力分类
        allowed, reason = check_tool_call(tool_name, bound_category, step_input)

        if not allowed:
            return {
                "step_id": step_id,
                "description": description,
                "tool": tool_name,
                "success": False,
                "data": "",
                "error": f"BOUND 拒绝: {reason}",
            }

        # ② 真正执行工具。tool_func 对应不同的工具函数
        tool_func = get_tool(tool_name)
        result: ToolResult = tool_func(ctx, step_input)

        return {
            "step_id": step_id,
            "description": description,
            "tool": tool_name,
            "success": result.success,                        # 工具执行成功与否
            "data": str(result.data) if result.data else "",  # 工具返回的原始数据
            "error": result.error or "",                      # 工具执行的错误信息
        }
    except Exception as e:
        logger.error("步骤 %s 执行异常: %s", step_id, e)
        return {
            "step_id": step_id,
            "description": description,
            "tool": tool_name,
            "success": False,
            "data": "",
            "error": str(e),
        }


# ── 2. LangGraph 节点入口 ──────────────────────────────────────

def task_step_executor(state: MainState, config: RunnableConfig | None = None) -> dict:
    """任务单步执行节点：执行 plan[current_step]，追加结果，步进 +1。

    LangGraph 节点签名统一为 (state, config) -> dict；本节点不调 LLM。

    Args:
        state: 当前 MainState
        config: LangGraph 传入的运行配置（本节点不使用）

    Returns:
        dict: State 更新字段
    """
    plan = state.get(StateField.PLAN, [])
    current_step = state.get(StateField.CURRENT_STEP, 0)
    session_id = state.get(StateField.SESSION_ID, "")
    trace_id = state.get(StateField.TRACE_ID, "")
    step_results = list(state.get(StateField.STEP_RESULTS, []))

    # 边界：plan 为空或已越界 → 不执行，原样返回
    if not plan or current_step >= len(plan):
        logger.warning("task_step_executor: plan 为空或 current_step 越界")
        return {}

    step = plan[current_step]
    t0 = time.monotonic()

    # ① 执行当前步
    result = _execute_single_step(step, session_id)
    step_results.append(result)

    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # ② trace 打点
    if trace_id:
        trace_plan_step_execute(
            trace_id,
            session_id,
            step_id=result.get("step_id", current_step + 1),
            tool=result.get("tool") or "",
            success=result.get("success", False),
            latency_ms=elapsed_ms,
            error=result.get("error", ""),
        )

    # ③ 步进：下次 replan 路由决定 continue 还是 aggregate
    return {
        StateField.STEP_RESULTS: step_results,
        StateField.CURRENT_STEP: current_step + 1,
    }