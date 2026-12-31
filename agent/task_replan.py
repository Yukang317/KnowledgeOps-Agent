"""
任务规划 - Phase 1 循环控制 / replan 路由

职责：
  step_executor 每步完成后，判断 continue（回 step_executor）还是 aggregate（去汇总）

数据流位置：
  task_step_executor → 【本模块】→ task_step_executor（循环）或 task_aggregate

Phase 1 简化：纯规则路由，不动态改 plan（LLM replan 留 Phase 2）
"""

from langchain_core.runnables import RunnableConfig
import logging

from agent.state import MainState, StateField

logger = logging.getLogger(__name__)

# 与 task_planner.DEFAULT_MAX_PLAN_STEPS 保持一致
DEFAULT_MAX_PLAN_STEPS = 5

# ── 1. 内部：判断是否该停止 ───────────────────────────────────

def _evaluate_replan(state: MainState) -> tuple[str, str]:
    """根据当前 State 判断下一步路由。

    Args:
        state: 当前 MainState

    Returns:
        (route_key, plan_stop_reason)
        route_key: "continue" 或 "aggregate"
        plan_stop_reason: 仅 aggregate 时有意义（completed / max_steps / step_failed）
    """
    plan = state.get(StateField.PLAN, [])                   
    current_step = state.get(StateField.CURRENT_STEP, 0)
    max_plan_steps = state.get(StateField.MAX_PLAN_STEPS, DEFAULT_MAX_PLAN_STEPS)
    step_results = state.get(StateField.STEP_RESULTS, [])

    # 规则 1：所有步骤已执行完（current_step 是 0-indexed，执行后 +1，所以 >= len 表示跑完）
    if not plan or current_step >= len(plan):
        # 返回二元组；此刻的值：路由="aggregate"（去汇总节点），原因="completed"。没步骤了不能再继续执行
        return "aggregate", "completed"

    # 规则 2：超出步骤预算（防 LLM 拆太细或循环失控）
    if current_step >= max_plan_steps:
        # 返回二元组；此刻的值：原因="max_steps"
        return "aggregate", "max_steps"

    # 规则 3：最近一步失败 → 停止，交给 aggregate 做降级汇总
    if step_results:
        last = step_results[-1]
        if not last.get("success", True):
            return "aggregate", "step_failed"

    # 否则继续执行下一步
    return "continue", ""


# ── 2. LangGraph 条件边路由键 ─────────────────────────────────
def get_replan_route_key(state: MainState) -> str:
    """把 State 转成 LangGraph conditional_edges 的路由键。

    用于 main_graph.py：
      task_replan → conditional_edges(get_replan_route_key, {
          "continue": "task_step_executor",
          "aggregate": "task_aggregate",
      })

    Args:
        state: 当前 MainState

    Returns:
        "continue" 或 "aggregate"
    """
    route_key, _ = _evaluate_replan(state)     # 调用 _evaluate_replan 判断下一步路由
    return route_key

# ── 3. LangGraph 节点入口 ──────────────────────────────────────

def task_replan(state: MainState, config: RunnableConfig | None = None) -> dict:
    """Replan 节点：评估路由，若即将结束则写入 plan_stop_reason。

    LangGraph 节点签名统一为 (state, config) -> dict；本节点不调 LLM。

    读取：plan, current_step, step_results, max_plan_steps
    写入：plan_stop_reason（仅 aggregate 路径）

    Args:
        state: 当前 MainState
        config: LangGraph 传入的运行配置（本节点不使用）

    Returns:
        dict: State 更新字段（continue 时返回空 dict）
    """
    route_key, stop_reason = _evaluate_replan(state)

    if route_key == "aggregate":
        logger.info("task_replan: 停止执行，原因=%s", stop_reason)
        return {StateField.PLAN_STOP_REASON: stop_reason}

    return {}