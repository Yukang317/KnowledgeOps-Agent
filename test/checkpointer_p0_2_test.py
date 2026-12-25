"""
P0-2 回归测试 — 启用检查点后 State 字段必须是「覆盖语义」，不能跨轮累积

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/checkpointer_p0_2_test.py

背景：
  以前 build_graph() 每轮新建图 + MemorySaver，State 不会跨轮保留，
  所以 reducer（Annotated[list, add] / add_messages）的累积行为看不出来。
  8.0a 把图提到模块级并换成 PostgresSaver 后，同一 session_id 的下一轮会
  从上一个检查点恢复 State —— 如果还带 reducer，历史消息会越滚越多、
  工具结果会残留到下一轮闲聊。

覆盖：
  1. MainState 的 history_messages / tool_results 注解没有 reducer
  2. 用真实 LangGraph StateGraph 复现：两轮写入同一字段是覆盖不是追加
  3. 传 tool_results=[] 能把旧值清空（add reducer 下 [] 清不掉）
  4. main_graph._invoke_with_trace 的 initial_state 显式清空 TOOL_RESULTS
"""

from __future__ import annotations

import inspect
from typing import Annotated, get_origin

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agent import main_graph
from agent.state import MainState, StateField

passed = 0
failed = 0


def check(name, actual, expected):
    """断言辅助：actual == expected 记 1 通过，否则记 1 失败并打印期望/实际。"""
    global passed, failed
    if actual == expected:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}\n     期望: {expected}\n     实际: {actual}")


print("── 1. MainState 注解无 reducer ──")
# 注解此刻值：history_messages 是 list[BaseMessage]（get_origin 为 list），tool_results 是 list
# 如果还是 Annotated[list, add] 这种写法，get_origin 会是 typing.Annotated → 说明还有 reducer
ann_history = MainState.__annotations__[StateField.HISTORY_MESSAGES]
ann_tools = MainState.__annotations__[StateField.TOOL_RESULTS]
check("history_messages 不是 Annotated（无 reducer）",
      get_origin(ann_history) is Annotated, False)
check("tool_results 不是 Annotated（无 reducer）",
      get_origin(ann_tools) is Annotated, False)

print("\n── 2 & 3. 真实 StateGraph 覆盖语义 ──")


def node_first(state):
    # 模拟第 1 轮：load_context 写入历史、tool_execute 写入工具结果
    # 此刻返回的 history 列表 1 条消息、tool_results 1 个 dict（rag_search 成功）
    return {
        StateField.HISTORY_MESSAGES: [HumanMessage(content="第一轮历史")],
        StateField.TOOL_RESULTS: [{"tool": "rag_search", "success": True}],
    }


def node_second(state):
    # 模拟第 2 轮闲聊：没有历史更新时应保持原样；这里直接写新值和空工具结果
    return {
        StateField.HISTORY_MESSAGES: [HumanMessage(content="第二轮历史")],
        StateField.TOOL_RESULTS: [],
    }


# 用真实 LangGraph StateGraph 复现主图的行为（不调 LLM、不连 PG）
graph = StateGraph(MainState)
graph.add_node("first", node_first)    # 节点名 "first" → 执行 node_first
graph.add_node("second", node_second)  # 节点名 "second" → 执行 node_second
graph.add_edge(START, "first")         # 起点 → first → second → 终点
graph.add_edge("first", "second")
graph.add_edge("second", END)
app = graph.compile()  # 不传 checkpointer，只用内存状态即可验证字段合并语义

# 初始状态故意预置一份「上一轮残留」：history 1 条 + tool_results 1 个旧工具结果
# 此刻值：history_messages=[HumanMessage(content="上一轮残留")]；tool_results=[{"tool": "old_tool"}]
initial = {
    StateField.SESSION_ID: "p0-2-test",
    StateField.USER_QUESTION: "测试问题",
    StateField.HISTORY_MESSAGES: [HumanMessage(content="上一轮残留")],
    StateField.TOOL_RESULTS: [{"tool": "old_tool"}],
}
out = app.invoke(initial)  # 执行图，拿到合并后的最终 State

check("history_messages 被覆盖为第二轮内容（不是 3 条相加）",
      [m.content for m in out[StateField.HISTORY_MESSAGES]], ["第二轮历史"])
check("传 tool_results=[] 能清空旧值",
      out[StateField.TOOL_RESULTS], [])

# 如果误加回 add reducer：history 会变成 3 条、tool_results 会残留，下面能抓住
check("tool_results 不带旧工具结果",
      any(r.get("tool") == "old_tool" for r in out[StateField.TOOL_RESULTS]), False)

print("\n── 4. _invoke_with_trace 显式清空 TOOL_RESULTS ──")
src = inspect.getsource(main_graph._invoke_with_trace)
check("initial_state 含 StateField.TOOL_RESULTS: []",
      "StateField.TOOL_RESULTS: []" in src, True)

# 确认 main_graph 不再每轮新建 MemorySaver（图提升后应由 get_checkpointer 提供）
mg_src = inspect.getsource(main_graph)
check("main_graph 不再使用 MemorySaver()", "checkpointer=MemorySaver()" in mg_src, False)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
