"""
任务规划 - replan 循环控制（规则短路；LLM 动态重规划见下方 TODO）

职责：
  step_executor 每步完成后，决定 continue（回 step_executor）还是 aggregate（去汇总）

数据流位置：
  task_step_executor → 【本模块】→ task_step_executor（循环）或 task_aggregate
  路由键 get_replan_route_key 是纯函数：只读 state，不调 LLM
"""

from langchain_core.runnables import RunnableConfig
import logging

from agent.llm_setting import get_llm
from agent.state import MainState, StateField

logger = logging.getLogger(__name__)

# 与 task_planner.DEFAULT_MAX_PLAN_STEPS 保持一致
DEFAULT_MAX_PLAN_STEPS = 5
# 喂给 LLM 的每条已完成结果截断长度（字符）；只用于重规划判断，不交付用户
REPLAN_RESULT_MAX_CHARS = 500
# LLM 单次最多可返回的剩余步骤数硬上限；实际还受剩余预算 max_steps - current_step 约束
REPLAN_MAX_NEW_STEPS = 5


# ── 1. 内部：规则短路 ──────────────────────────────────────────

def _evaluate_rules(state: MainState) -> tuple[str, str]:
    """纯规则判断下一步路由（先于 LLM，3 条规则优先级固定）。

    Args:
        state: 当前 MainState

    Returns:
        (route_key, stop_reason)
        route_key: "continue" 或 "aggregate"
        stop_reason: 仅 aggregate 时有意义（completed / max_steps / step_failed），否则 ""
    """
    plan = state.get(StateField.PLAN, [])
    current_step = state.get(StateField.CURRENT_STEP, 0)
    max_plan_steps = state.get(StateField.MAX_PLAN_STEPS, DEFAULT_MAX_PLAN_STEPS)
    step_results = state.get(StateField.STEP_RESULTS, [])

    # 规则 1：所有步骤已执行完（current_step 是 0-indexed，执行后 +1，所以 >= len 表示跑完）
    if not plan or current_step >= len(plan):
        # 此刻的值：路由="aggregate"，原因="completed"；没步骤了不能再继续执行
        return "aggregate", "completed"

    # 规则 2：超出步骤预算（防 LLM 拆太细或循环失控）
    if current_step >= max_plan_steps:
        # 此刻的值：原因="max_steps"
        return "aggregate", "max_steps"

    # 规则 3：最近一步失败 → 停止，交给 aggregate 做降级汇总
    if step_results:
        last = step_results[-1]
        if not last.get("success", True):
            return "aggregate", "step_failed"

    # 三条规则都没命中：允许继续下一步
    return "continue", ""


# ── 2. LangGraph 条件边路由键（纯函数，不调 LLM）───────────────

def get_replan_route_key(state: MainState) -> str:
    """把 State 转成 LangGraph conditional_edges 的路由键。

    纯函数：只读 state。若 task_replan 节点已写入 replan_stop（LLM 主动收尾）
    → aggregate；否则重跑规则短路判断（覆盖 completed / max_steps / step_failed）。

    Args:
        state: 当前 MainState

    Returns:
        "continue" 或 "aggregate"
    """
    # 此刻的值例：plan_stop_reason="replan_stop" → 直接去汇总
    if state.get(StateField.PLAN_STOP_REASON, "") == "replan_stop":
        return "aggregate"
    route_key, _ = _evaluate_rules(state)
    return route_key


# ── 3. LangGraph 节点入口 ──────────────────────────────────────

def task_replan(state: MainState, config: RunnableConfig | None = None) -> dict:
    """Replan 节点：规则短路优先，规则未命中时再交给 LLM 重规划（待接入）。

    读取：plan, current_step, step_results, max_plan_steps, plan_stop_reason
    写入：plan_stop_reason（停止路径）

    Args:
        state: 当前 MainState
        config: LangGraph 传入的运行配置（本节点不使用）

    Returns:
        dict: State 更新字段（continue 路径暂时返回空 dict）
    """
    route_key, stop_reason = _evaluate_rules(state)

    if route_key == "aggregate":
        logger.info("task_replan: 停止执行，原因=%s", stop_reason)
        return {StateField.PLAN_STOP_REASON: stop_reason}

    # TODO(Task 2): 规则未命中 → 调 1 次 LLM 重规划剩余步骤
    return {}
