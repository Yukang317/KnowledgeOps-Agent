"""灌库子图组装（阶段 8.1 切片 1）。

整体数据流（谁调用谁）：
  app.create_ingest_task / confirm_ingest_task
    → 后台线程 _worker
      → run_ingest_graph（nodes.py）
        → get_ingest_graph()  → build_ingest_graph()
        → graph.invoke(initial 或 Command(resume=...))

图里的节点只负责“读 state → 做事 → 返回 state 更新 / Command”；
真正把图跑起来的入口在 nodes.run_ingest_graph。
"""

from __future__ import annotations

import threading

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.checkpointer import get_checkpointer
from agent.subgraphs.ingest import nodes
from agent.subgraphs.ingest.state import IngestState


_DEFAULT_CHECKPOINTER = object()   # 哨兵：区分“没传参数（用 PostgresSaver）”和“显式传 None（不挂检查点）”


def build_ingest_graph(checkpointer=_DEFAULT_CHECKPOINTER) -> CompiledStateGraph:
    """构建并编译灌库子图。

    参数:
        checkpointer: LangGraph 的检查点保存器。
            - 不传（默认）：用 get_checkpointer() 返回的 PostgresSaver 单例（线上/测试外部调用）；
            - 传 None：不挂 checkpointer（只给 `langgraph dev` 本地调试入口用，Studio 会自己管持久化）；
            - 传 MemorySaver 等对象：用传入的（单测传 MemorySaver 隔离真实 PG）。

    返回:
        CompiledStateGraph：编译后的图，可调用 .invoke() 运行或恢复。
    """
    # 语法：StateGraph(状态 schema) 创建状态图；此刻图共享状态字段是 IngestState（state.py:88-112）
    graph = StateGraph(IngestState)

    # 注册节点：第一个参数是“图上节点名”，第二个参数是函数对象（不是函数调用）
    # 为什么节点名重要：progress[i].node、agent_tasks.current_node 和字符串边都要用它
    graph.add_node("intake", nodes.intake_node)
    graph.add_node("analyze", nodes.analyze_node)
    graph.add_node("dedup", nodes.dedup_node)       # 切 2：重复/同名/新文档判断，重复时 goto END
    graph.add_node("survey", nodes.survey_node)     # #29：短文档全文 / 长文档 Map-Reduce 导读
    graph.add_node("propose", nodes.propose_node)
    graph.add_node("hitl_1", nodes.hitl_1_node)     # 内部 interrupt 挂起，等人工确认 #1
    graph.add_node("apply", nodes.apply_node)
    graph.add_node("hitl_2", nodes.hitl_2_node)     # 内部 interrupt 挂起，等人工确认 #2
    graph.add_node("commit", nodes.commit_node)     # 唯一写最终三存储的节点
    graph.add_node("verify", nodes.verify_node)
    graph.add_node("cleanup", nodes.cleanup_node)   # hitl_1 / hitl_2 的 discard 共用

    # 固定边：START / END 是 LangGraph 的固定入口 / 出口常量
    graph.add_edge(START, "intake")     # 首次 invoke 从 intake 开始
    graph.add_edge("intake", "analyze") # intake 完固定去 analyze
    graph.add_edge("analyze", "dedup")  # 切 2：analyze 算完 content_hash 先去 dedup
    # 注意：dedup 后面没有固定边，它返回 Command(goto="survey"/END) 自己选（#29）
    graph.add_edge("survey", "propose")  # survey 准备好材料后固定去 propose
    graph.add_edge("propose", "hitl_1")
    # 注意：hitl_1 后面没有固定边，它返回 Command(goto="apply"/"cleanup") 自己选
    graph.add_edge("apply", "hitl_2")   # hitl_1 选 ok 后进入 apply，随后固定去 hitl_2
    graph.add_edge("commit", "verify")
    graph.add_edge("verify", END)       # verify 不论成功失败都到 END（失败已在节点里标 failed）
    graph.add_edge("cleanup", END)

    # 语法：compile 把节点和边变成可执行图，同时把检查点保存器挂到图上
    # 此刻：没传参数才回退 PostgresSaver；显式传 None 时 compile 不挂检查点
    if checkpointer is _DEFAULT_CHECKPOINTER:
        checkpointer = get_checkpointer()
    return graph.compile(checkpointer=checkpointer)


# 模块级单例缓存：图编译不便宜，避免每次请求重新构建
_INGEST_GRAPH: CompiledStateGraph | None = None
_INGEST_GRAPH_LOCK = threading.Lock()   # 线程锁：多个请求线程同时首次调用时只编译一次


def get_ingest_graph() -> CompiledStateGraph:
    """懒加载灌库子图单例（双检锁）。

    为什么用双检锁：
      1) 第一次不加锁快速判断，已初始化就直接返回；
      2) 没初始化才加锁，锁内再查一次，防止等锁期间别的线程已经建好。
    """
    global _INGEST_GRAPH
    if _INGEST_GRAPH is not None:       # 快路径：已经建好，直接返回
        return _INGEST_GRAPH
    with _INGEST_GRAPH_LOCK:            # 慢路径：加锁
        if _INGEST_GRAPH is None:       # 锁内再检查一次（可能别的线程刚建好）
            _INGEST_GRAPH = build_ingest_graph()
        return _INGEST_GRAPH
