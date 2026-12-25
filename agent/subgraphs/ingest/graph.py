"""灌库子图组装（阶段 8.1 切片 1）。"""

from __future__ import annotations

import threading

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.checkpointer import get_checkpointer
from agent.subgraphs.ingest import nodes
from agent.subgraphs.ingest.state import IngestState


def build_ingest_graph(checkpointer=None) -> CompiledStateGraph:
    """构建灌库子图；不传 checkpointer 时使用 PostgresSaver 单例。"""
    graph = StateGraph(IngestState)

    graph.add_node("intake", nodes.intake_node)
    graph.add_node("analyze", nodes.analyze_node)
    graph.add_node("propose", nodes.propose_node)
    graph.add_node("hitl_1", nodes.hitl_1_node)
    graph.add_node("apply", nodes.apply_node)
    graph.add_node("hitl_2", nodes.hitl_2_node)
    graph.add_node("commit", nodes.commit_node)
    graph.add_node("verify", nodes.verify_node)
    graph.add_node("cleanup", nodes.cleanup_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "analyze")
    graph.add_edge("analyze", "propose")
    graph.add_edge("propose", "hitl_1")
    graph.add_edge("apply", "hitl_2")
    graph.add_edge("commit", "verify")
    graph.add_edge("verify", END)
    graph.add_edge("cleanup", END)

    return graph.compile(checkpointer=checkpointer or get_checkpointer())


_INGEST_GRAPH: CompiledStateGraph | None = None
_INGEST_GRAPH_LOCK = threading.Lock()


def get_ingest_graph() -> CompiledStateGraph:
    """懒加载灌库子图单例（双检锁）。"""
    global _INGEST_GRAPH
    if _INGEST_GRAPH is not None:
        return _INGEST_GRAPH
    with _INGEST_GRAPH_LOCK:
        if _INGEST_GRAPH is None:
            _INGEST_GRAPH = build_ingest_graph()
        return _INGEST_GRAPH
