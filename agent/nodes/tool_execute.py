"""
工具执行节点 — 单工具调用 + while-true 循环 + BOUND 安检

数据流位置：
  intent_route(use_tool) → 【本节点】 → result_synthesis → memory_update → END

从 main_graph.py 拆出（#22）：循环预算常量、_should_continue_by_observation、
tool_execute 节点都只和工具调用有关，不应和图画法/入口封装堆在一个文件里。
"""

from langchain_core.runnables import RunnableConfig
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from agent.bound import check_tool_call
from agent.llm_setting import get_llm, invoke_llm_safe
from agent.state import MainState, StateField
from agent.tools.base import ToolContext, ToolResult
from agent.tools.registry import get_tool, get_tool_bound
from agent.trace import trace_bound_check, trace_tool_execute

# ── 循环预算默认值 ────────────────────────────────────────────

DEFAULT_MAX_TURNS = 3           # 最大循环次数
DEFAULT_TIME_BUDGET_MS = 30_000  # 总超时预算 30 秒
# 软 token 预算：每轮估算 len(question)+len(data)，累加超阈值则停
DEFAULT_TOKEN_BUDGET_ESTIMATE = 8_000  # 软 token 预算 8000


def _should_continue_by_observation(
    question: str,
    latest_tool_result: ToolResult,
    turn_count: int,
    max_turns: int,
    elapsed_ms: int,
    time_budget_ms: int,
    model: BaseChatModel,
) -> tuple[bool, str, str]:
    """规则优先 + LLM 兜底：判断是否需要继续调用工具。

    Args:
        question: 用户问题
        latest_tool_result: 最新工具结果
        turn_count: 当前循环次数
        max_turns: 最大循环次数
        elapsed_ms: 当前累计耗时（毫秒）
        time_budget_ms: 总超时预算（毫秒）
        model: LangChain ChatModel 实例

    Returns:
        tuple[bool, str, str]: (是否继续, 原因, 下一轮查询)；不继续时下一轮查询为空串
    """
    # 规则 1：达到最大次数
    if turn_count >= max_turns:
        return False, "reach_max_turns", ""

    # 规则 2：工具执行失败
    if not latest_tool_result.success:
        return False, "tool_failed", ""

    # 规则 3：超时
    if elapsed_ms >= time_budget_ms:
        return False, "timeout", ""

    # 规则 4：结果已充分（>80 字符）
    data_str = str(latest_tool_result.data) if latest_tool_result.data else ""
    if len(data_str) > 80:
        return False, "enough_information", ""

    # 规则 5：LLM 兜底（只有前面规则都没命中才多花一次 LLM 调用）
    prompt = (
        f"用户问题：{question}\n"
        f"工具返回内容：{data_str[:500]}\n\n"
        f"以上信息是否足够回答用户问题？\n"
        f"如果足够，只回复 STOP。\n"
        f"如果还需要更多信息，只回复 CONTINUE|<改写后的更具体查询>。\n"
        f"不要解释，不要任何其他文字。"
    )
    answer = invoke_llm_safe(
        [HumanMessage(content=prompt)],
        model=model,
        fallback="",  # 置空以便下面如实把原因记成 llm_error
    ).strip()

    if not answer:
        return False, "llm_error", ""

    if "CONTINUE" in answer.upper():
        # 切 "|" 必须用原始 answer（.upper() 会把英文改写全变大写）
        next_query = answer.split("|", 1)[1].strip() if "|" in answer else ""
        return True, "llm_continue", next_query or question    # 没给改写就回退原问题

    return False, "llm_stop", ""


def tool_execute(state: MainState, config: RunnableConfig | None = None) -> dict:
    """执行路由选中的工具，返回 ToolResult 列表。

    intent_route 已把 target_tool 写入 State。每次真正调用工具前先过 BOUND：
    get_tool_bound 取注册表声明能力 → check_tool_call 做能力白名单 + 入参检查。
    循环最多 max_turns 轮，受时间预算与软 token 预算约束。

    Args:
        state: 当前 MainState，读取 target_tool / user_question / session_id 等
        config: LangGraph 传入的运行配置（本节点不使用）

    Returns:
        dict: {TOOL_RESULTS, NEED_CONTINUE, TURN_COUNT, LOOP_STOP_REASON,
               TOOL_BUDGET_USED, TOKEN_BUDGET_USED_ESTIMATE, ELAPSED_MS}
    """
    target_tool = state.get(StateField.TARGET_TOOL, "")
    question = state.get(StateField.USER_QUESTION, "")
    session_id = state.get(StateField.SESSION_ID, "")
    trace_id = state.get(StateField.TRACE_ID, "")

    question_for_tool = question      # 本轮实际发给工具的问题（LLM 改写后会在循环里替换）

    # 循环控制变量从 State 取，缺省用模块常量
    max_turns = state.get(StateField.MAX_TURNS, DEFAULT_MAX_TURNS)
    time_budget_ms = state.get(StateField.TIME_BUDGET_MS, DEFAULT_TIME_BUDGET_MS)
    token_budget_limit = state.get(
        StateField.TOKEN_BUDGET_ESTIMATE, DEFAULT_TOKEN_BUDGET_ESTIMATE
    )

    # 初始化：结果列表 + 计时起点 + 软 token 累计
    tool_results_list: list[ToolResult] = []
    turn_count = 0
    token_budget_used_estimate = 0
    node_t0 = time.monotonic()
    loop_stop_reason = "unknown"
    model = get_llm()                 # 进程内 LLM 单例（测试时 patch 本模块 get_llm）

    # 循环执行工具调用，直到达到最大循环次数 / 超时 / 结果足够
    while turn_count < max_turns:

        # ── 第 1 步：BOUND 安检（确定性代码，不信任 LLM）──
        try:
            # 从注册表查这个工具的真实能力分类（READ_ONLY / NETWORK / WRITE）
            bound_category = get_tool_bound(target_tool)
            # 能力白名单 + 真实入参检查（target 传本轮实际查询变量）
            allowed, reason = check_tool_call(target_tool, bound_category, question_for_tool)

            # 记录安检结果（无论通过与否）
            if trace_id:
                trace_bound_check(
                    trace_id,
                    session_id,
                    target_tool=target_tool,
                    allowed=allowed,
                    reason=reason or "",
                )

            if not allowed:
                loop_stop_reason = "bound_rejected"
                tool_results_list.append(ToolResult(success=False, data="", error=reason or "BOUND 拒绝"))
                break   # 不 return，统一走底部返回值逻辑

        except Exception as e:
            if trace_id:
                trace_bound_check(
                    trace_id,
                    session_id,
                    target_tool=target_tool,
                    allowed=False,
                    reason=str(e),
                )

            loop_stop_reason = "tool_setup_error"
            tool_results_list.append(ToolResult(success=False, data="", error=str(e)))
            break

        # ── 第 2 步：安检通过，真正执行工具 ──
        t0 = time.monotonic()
        try:
            tool_func = get_tool(target_tool)           # 从注册表拿函数
            ctx = ToolContext(session_id=session_id)    # 构造调用上下文
            result = tool_func(ctx, question_for_tool)  # 执行工具 → ToolResult
        except Exception as e:
            result = ToolResult(success=False, data="", error=str(e))

        step_ms = int((time.monotonic() - t0) * 1000)   # 本次工具耗时（毫秒）

        # ── 第 3 步：累积结果 ──
        tool_results_list.append(result)

        # ── 第 4 步：trace 打点 ──
        if trace_id:
            trace_tool_execute(
                trace_id,
                session_id,
                target_tool=target_tool,
                success=result.success,
                latency_ms=step_ms,
                error=result.error or "",
            )

        # ── 第 5 步：轮次 +1 ──
        turn_count += 1

        # ── 第 5.5 步：token 软预算（每轮估算 question + data 字符数）──
        data_str = str(result.data) if result.data else ""
        token_budget_used_estimate += len(question_for_tool) + len(data_str)
        if token_budget_used_estimate >= token_budget_limit:
            loop_stop_reason = "budget_exceeded"
            break

        # ── 第 6 步：判断是否继续下一轮 ──
        total_elapsed = int((time.monotonic() - node_t0) * 1000)
        should_continue, reason, next_query = _should_continue_by_observation(
            question=question,          # 这里仍传原问题
            latest_tool_result=result,
            turn_count=turn_count,
            max_turns=max_turns,
            elapsed_ms=total_elapsed,
            time_budget_ms=time_budget_ms,
            model=model,
        )

        if not should_continue:
            loop_stop_reason = reason
            break
        question_for_tool = next_query    # 继续时把改写查询带给下一轮

    if loop_stop_reason == "unknown":
        loop_stop_reason = "reach_max_turns"

    total_elapsed_ms = int((time.monotonic() - node_t0) * 1000)

    return {
        StateField.TOOL_RESULTS: tool_results_list,
        StateField.NEED_CONTINUE: False,      # Graph 路由不回头 → 不继续调用工具
        StateField.TURN_COUNT: turn_count,
        StateField.LOOP_STOP_REASON: loop_stop_reason,
        StateField.TOOL_BUDGET_USED: turn_count,
        StateField.TOKEN_BUDGET_USED_ESTIMATE: token_budget_used_estimate,
        StateField.ELAPSED_MS: total_elapsed_ms,
    }
