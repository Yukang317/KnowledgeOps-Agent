"""
任务规划 - Phase 1 汇总交付节点

职责：
  plan + step_results → LLM 结构化汇总 → final_response → 写 PG

数据流位置：
  task_replan(aggregate) → 【本节点】 → memory_update
  （跳过通用 result_synthesis，因为任务交付需要专属 prompt）
"""

from __future__ import annotations

import logging
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.bound import get_bound_summary
from agent.state import MainState, StateField
from agent.trace import trace_plan_aggregate
from db import save_message

logger = logging.getLogger(__name__)

# 汇总 prompt：要求结构化交付，适合学习计划/调研报告类任务
AGGREGATE_SYSTEM_PROMPT = """你是一位**个人学习规划师**（Learning Planner）——擅长把多步检索结果整合成可执行的行动计划。
你的读者是正在自学 AI 工程的用户，需要清晰、具体、可落地的交付物，而不是空洞的建议。

## 用户画像
{memory_context}

## 原始任务
{question}

## 各步执行结果
{steps_context}

## 停止原因
{plan_stop_reason}

## 输出结构（必须包含以下 Markdown 标题）
## 任务目标
（一句话概括用户要什么）

## 执行摘要
（逐步说明每步做了什么、得到了什么）

## 交付物
（核心产出：学习计划表 / 调研结论 / 行动清单，要具体可执行）

## 参考来源
（标注哪些信息来自知识库检索、哪些来自外网搜索；若某步失败请诚实说明）

## 写作规则
1. 基于「各步执行结果」汇总，不要编造未检索到的内容
2. 若停止原因为 step_failed，在交付物中说明受限之处并给出能做的部分
3. 用中文，400~800 字，条理清晰
4. 不暴露内部实现细节（如「我调用了 rag_search」）

{bound_summary}
"""



# ── 1. 格式化步骤结果 ─────────────────────────────────────────

def _format_step_results(plan: list[dict], step_results: list[dict]) -> str:
    """把 plan + step_results 格式化为 LLM 可读的上下文文本。

    Args:
        plan: 规划步骤列表
        step_results: 每步执行结果列表

    Returns:
        多行文本，供 aggregate prompt 注入
    """
    if not plan and not step_results:
        return "（无步骤执行记录）"

    lines: list[str] = []
    # 按 step_id 对齐 plan 与 result（长度可能不一致，取较长者）
    result_by_id = {r.get("step_id"): r for r in step_results}

    for step in plan:
        sid = step.get("step_id", "?")
        desc = step.get("description", "")
        tool = step.get("tool") or "（汇总步骤）"
        result = result_by_id.get(sid, {})

        lines.append(f"### 步骤 {sid}: {desc}")
        lines.append(f"- 工具: {tool}")
        if result:
            status = "成功" if result.get("success") else "失败"
            lines.append(f"- 状态: {status}")
            data = str(result.get("data", "")).strip()
            if data:
                # 截断过长工具输出，避免撑爆 context
                lines.append(f"- 结果: {data[:1200]}")
            err = str(result.get("error", "")).strip()
            if err:
                lines.append(f"- 错误: {err}")
        else:
            lines.append("- 状态: 未执行")
        lines.append("")

    return "\n".join(lines).strip()


# ── 2. LLM 生成汇总回复 ──────────────────────────────────────

def generate_aggregate_response(
    question: str,
    memory_context: str,
    steps_context: str,
    plan_stop_reason: str,
    model: BaseChatModel,
) -> str:
    """调用 LLM 生成结构化任务交付回复。

    Args:
        question: 用户原始任务
        memory_context: MEMORY.md 内容
        steps_context: _format_step_results 的输出
        plan_stop_reason: completed / max_steps / step_failed 等
        model: LangChain ChatModel 实例

    Returns:
        汇总后的 final_response 文本
    """
    system_content = AGGREGATE_SYSTEM_PROMPT.format(
        memory_context=memory_context.strip() or "（暂无）",
        question=question,
        steps_context=steps_context or "（无步骤结果）",
        plan_stop_reason=plan_stop_reason or "unknown",
        bound_summary=get_bound_summary(),
    )

    messages = [
        SystemMessage(content=system_content),
        HumanMessage(content="请根据以上信息输出结构化交付。"),
    ]

    try:
        response = model.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)
        return answer.strip() if isinstance(answer, str) else str(answer).strip()
    except Exception as e:
        logger.error("汇总 LLM 调用失败: %s", e)
        return (
            f"任务汇总失败（{e}）。\n\n"
            f"已完成的步骤数：{steps_context.count('### 步骤')}\n"
            f"停止原因：{plan_stop_reason}"
        )


# ── 3. LangGraph 节点入口 ──────────────────────────────────────

def task_aggregate(state: MainState, model: BaseChatModel) -> dict:
    """任务汇总节点：整合各步结果 → LLM 结构化交付 → 写 PG → final_response。

    LangGraph 节点签名：(state, model) -> dict。
    main_graph.py 适配层负责注入 model。

    读取：
      user_question, memory_context, plan, step_results, plan_stop_reason, session_id, trace_id
    写入：
      final_response

    注意：task 路径不经过 result_synthesis，PG 消息保存在此补做（同 inspire_converge）。

    Args:
        state: 当前 MainState
        model: LangChain ChatModel 实例

    Returns:
        dict: {FINAL_RESPONSE: str}
    """
    question = state.get(StateField.USER_QUESTION, "")
    memory_context = state.get(StateField.MEMORY_CONTEXT, "")
    plan = state.get(StateField.PLAN, [])
    step_results = state.get(StateField.STEP_RESULTS, [])
    plan_stop_reason = state.get(StateField.PLAN_STOP_REASON, "unknown")
    session_id = state.get(StateField.SESSION_ID, "")
    trace_id = state.get(StateField.TRACE_ID, "")

    t0 = time.monotonic()

    # ① 格式化各步结果
    steps_context = _format_step_results(plan, step_results)

    # ② LLM 汇总合成
    final_response = generate_aggregate_response(
        question=question,
        memory_context=memory_context,
        steps_context=steps_context,
        plan_stop_reason=plan_stop_reason,
        model=model,
    )

    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # ③ trace 打点
    if trace_id:
        trace_plan_aggregate(
            trace_id,
            session_id,
            plan_stop_reason=plan_stop_reason,
            steps_completed=len(step_results),
            latency_ms=elapsed_ms,
        )
    
    # ④ 保存消息到 PG（result_synthesis 的职责，task 路径在此补做）
    try:
        save_message(session_id, "user", question)
        save_message(session_id, "assistant", final_response)
    except Exception as e:
        logger.error("PG 消息保存失败: %s", e)

    # ⑤ 返回 State 更新
    return {
        StateField.FINAL_RESPONSE: final_response,
    }