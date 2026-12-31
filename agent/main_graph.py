"""
主图构建 — LangGraph StateGraph 组装 + 运行入口

流程：START → load_context → intent_route（条件分支）
  general_chat → result_synthesis；use_tool → tool_execute → result_synthesis；
  inspire → inspire_diverge → inspire_converge；
  task → task_planner → task_step_executor ⇄ task_replan → task_aggregate；
  以上分支最终都 → memory_update → END。

节点签名统一为 (state, config) -> dict；tool_execute 已搬到 agent/nodes/tool_execute.py。
"""

from __future__ import annotations
import threading
import time

from langgraph.graph import START, END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.checkpointer import get_checkpointer
from agent.inspire_converge import inspire_converge
from agent.inspire_diverge import inspire_diverge
from agent.nodes import load_context, memory_update, result_synthesis, tool_execute
from agent.router import get_route_key, intent_route_node
from agent.state import MainState, StateField
from agent.task_aggregate import task_aggregate
from agent.task_planner import task_planner
from agent.task_replan import get_replan_route_key, task_replan
from agent.task_step_executor import task_step_executor
from agent.trace import agent_trace_context, trace_run_end

def build_graph() -> CompiledStateGraph:
    """构建并编译 Agent 主图：注册 (state, config) 节点 → 连边 → 编译（绑定 PG 检查点）。"""
    graph = StateGraph(MainState)

    # 节点注册（全部原生 (state, config) 签名，不再有适配闭包）
    graph.add_node("load_context", load_context)
    graph.add_node("intent_route", intent_route_node)
    graph.add_node("tool_execute", tool_execute)
    graph.add_node("result_synthesis", result_synthesis)
    graph.add_node("memory_update", memory_update)
    graph.add_node("inspire_diverge", inspire_diverge)
    graph.add_node("inspire_converge", inspire_converge)
    graph.add_node("task_planner", task_planner)
    graph.add_node("task_step_executor", task_step_executor)
    graph.add_node("task_replan", task_replan)
    graph.add_node("task_aggregate", task_aggregate)

    # 固定入口边 + 意图条件边
    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "intent_route")
    graph.add_conditional_edges(
        "intent_route",
        lambda state: get_route_key(
            intent=state.get(StateField.INTENT, "general_chat"),
            target_tool=state.get(StateField.TARGET_TOOL),
        ),
        {
            "use_tool": "tool_execute",
            "inspire": "inspire_diverge",
            "general_chat": "result_synthesis",
            "task": "task_planner",
        },
    )

    # task 分支：planner → step_executor ⇄ replan → aggregate → memory_update
    graph.add_edge("task_planner", "task_step_executor")
    graph.add_edge("task_step_executor", "task_replan")
    graph.add_conditional_edges(
        "task_replan",
        get_replan_route_key,
        {"continue": "task_step_executor", "aggregate": "task_aggregate"},
    )
    graph.add_edge("task_aggregate", "memory_update")

    # 其余分支汇聚到 memory_update → END
    graph.add_edge("tool_execute", "result_synthesis")
    graph.add_edge("inspire_diverge", "inspire_converge")
    graph.add_edge("inspire_converge", "memory_update")
    graph.add_edge("result_synthesis", "memory_update")
    graph.add_edge("memory_update", END)

    # 编译并绑定 PG 检查点单例（get_checkpointer 懒加载 + 双检锁）
    return graph.compile(checkpointer=get_checkpointer())

# 图单例：整个进程只编译一次（每轮重建会换 saver，上一轮存档就找不回来）
_GRAPH: CompiledStateGraph | None = None
_GRAPH_LOCK = threading.Lock()

def get_graph() -> CompiledStateGraph:
    """懒加载编译后的主图单例（双检锁，防并发首请求重复编译）。"""
    global _GRAPH
    if _GRAPH is not None:
        return _GRAPH
    with _GRAPH_LOCK:
        if _GRAPH is not None:
            return _GRAPH
        _GRAPH = build_graph()
        return _GRAPH

def _invoke_with_trace(session_id: str, question: str) -> dict:
    """执行 graph.invoke 并写入 run_start / run_end 追踪事件，返回最终 State。"""
    graph = get_graph()

    with agent_trace_context(session_id, question) as ctx:  # 进入时生成 trace_id 和起始 t0
        trace_id = ctx["trace_id"]
        t0 = ctx["t0"]

        # 每轮初始状态：覆盖同名字段；tool_results 显式清空避免上一轮残留
        initial_state: MainState = {
            StateField.SESSION_ID: session_id,
            StateField.USER_QUESTION: question,
            StateField.TRACE_ID: trace_id,
            StateField.TOOL_RESULTS: [],
        }

        try:
            final_state = graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": session_id}},
            )
        except Exception as e:
            trace_run_end(
                trace_id,
                session_id,
                latency_ms=int((time.monotonic() - t0) * 1000),
                intent="",
                target_tool="",
                error=str(e),
            )
            raise

        trace_run_end(
            trace_id,
            session_id,
            latency_ms=int((time.monotonic() - t0) * 1000),
            intent=final_state.get(StateField.INTENT, ""),
            target_tool=final_state.get(StateField.TARGET_TOOL, ""),
            final_response_preview=final_state.get(StateField.FINAL_RESPONSE, ""),
        )
        return final_state

def run_graph_debug(session_id: str, question: str) -> dict:
    """调试入口：返回完整 State + H2 追踪已写入 JSONL。"""
    return _invoke_with_trace(session_id, question)

def run_graph(session_id: str, question: str) -> str:
    """生产入口：/chat/graph 调用，返回 AI 回复文本。"""
    return _invoke_with_trace(session_id, question).get(StateField.FINAL_RESPONSE, "")
