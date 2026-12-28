"""LangGraph CLI / Studio 本地调试入口（阶段 8.1 切片 1）。

用途：
  仅给 `langgraph dev` 当图入口用，不参与线上 app.py 运行时；
  线上仍然由 nodes.run_ingest_graph + PostgresSaver 运行/恢复。

为什么单独建这个文件：
  graph.py 的 get_ingest_graph() 是懒加载函数且默认连 PostgresSaver；
  langgraph.json 需要导出一个模块级 graph 变量，所以这里显式构建一次。
  Studio 本地服务要求图的 compile 不挂自定义 checkpointer（由平台自己管持久化），
  所以这里显式传 checkpointer=None。
"""

from agent.subgraphs.ingest.graph import build_ingest_graph

# 语法：模块级变量，langgraph.json 用 "./agent/subgraphs/ingest/langgraph_entry.py:graph" 引用它
# 此刻 checkpointer=None → compile 不带检查点；Studio dev server 会自己管理线程状态
graph = build_ingest_graph(checkpointer=None)
