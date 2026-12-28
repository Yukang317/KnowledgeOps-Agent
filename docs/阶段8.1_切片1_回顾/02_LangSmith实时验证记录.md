# 阶段 8.1 切片 1 · LangSmith 实时验证记录

> 日期：2026-12-28
> 目的：按“先写函数卡 → 扫代码 → 用 LangSmith 实跑对照”的 B 路径，逐时间点核对每个节点 state / 任务行 / 结果。
> 对应函数卡：`../面试题卡/阶段8.1_切片1.md`（函数卡 / 概念卡 / 自测题）
> 项目：LangSmith project `personal-assistant`
> 说明：本次直接调用 `nodes.prepare_upload` + `nodes.run_ingest_graph`，没有起 HTTP 服务，也没有初始化 RagService；因此 `bm25_updated=False`、verify 的 `bm25_ok=None`（这是 `_verify_document` 允许的“未检查”状态），其余 PG/Milvus 写入与 verify 全部通过。



[https://smith.langchain.com/studio/thread?baseUrl=http%3A%2F%2F127.0.0.1%3A2024&render=interact](https://smith.langchain.com/studio/thread?baseUrl=http%3A%2F%2F127.0.0.1%3A2024&render=interact)

上面的网址是

## 一、验证文件与任务

- 文件名：`acceptance_langsmith_20261228_7b3a2b.md`
- 任务 ID（`task_id` = `thread_id` = `job_id`）：`4692ea5d-8eca-529f-96df-c4e4d58020ad`
- 最终 `object_key`：`documents/2026/12/acceptance_langsmith_20261228_7b3a2b.md`
- 清理：验证完成后已调用 `DocumentIndexer.delete_document` + `db.delete_document_by_key` + 删除 `agent_tasks` 任务行；staging 临时文件由 verify 成功时删除。

## 二、三次 invoke 的 state 变化（对照函数卡）

### 第 1 次：首次 `run_ingest_graph(task_id)` → 停在 HITL#1

- 任务行：`status=waiting_confirm_1`，`current_node=hitl_1`
- `progress` 节点：`["intake", "analyze", "propose"]`
- `payload`：有 `proposal`（title `兰斯史密斯验证文档`，confidence `0.72`）；无 `staging` / `commit_result` / `verify_result`
- 返回 dict 的键：`task_id, job_id, filename, object_key, staging_key, file_md5, file_type, file_size, analysis, proposal, progress, __interrupt__`

对应函数卡：

- `intake_node`：确认 staging 存在并标 running ✅
- `analyze_node`：写入 `analysis`（只有预览，不存全文）✅
- `propose_node`：写入 `proposal` 并停在 `hitl_1_node` 的 `interrupt()` ✅

LangSmith trace（根 + 节点 + LLM 子调用）：

- URL：https://smith.langchain.com/o/54650896-046e-422f-aa57-dc14e638ac54/projects/p/dea5f04f-d474-4a7e-a0eb-7a7bdb968dab/r/01a2bce5-2704-7232-9d95-2ca27bf845c8?poll=true
- trace_id：`01a2bce5-2704-7232-9d95-2ca27bf845c8`
- 节点：`LangGraph(success)` → `intake(success)` → `analyze(success)` → `propose(success)` → `ChatOpenAI(success)` → `hitl_1(interrupted)`
- 根输入键：`file_md5, file_size, file_type, filename, job_id, object_key, progress, staging_key, task_id`（与 `run_ingest_graph` 构造的 9 个初始键一致）

### 第 2 次：`run_ingest_graph(task_id, resume_value={"decision": "ok"})` → 停在 HITL#2

- 任务行：`status=waiting_confirm_2`，`current_node=hitl_2`
- `progress` 节点：`["intake", "analyze", "propose", "hitl_1", "apply"]`
- `payload`：新增 `staging`（`parent_count=1`，`child_count=1`）和 `decision1=ok`；仍无 `commit_result` / `verify_result`
- 返回 dict 新增 `staging`、`decision1`，仍有 `__interrupt__`

对应函数卡：

- 恢复时 `hitl_1` 节点从头重跑但 `progress` 只在 `interrupt()` 后追加（progress 里 `hitl_1` 只有一条）✅
- `apply_node` 只写 `staging` 摘要，不写最终三存储（此时无 `commit_result`）✅

LangSmith trace：

- URL：https://smith.langchain.com/o/54650896-046e-422f-aa57-dc14e638ac54/projects/p/dea5f04f-d474-4a7e-a0eb-7a7bdb968dab/r/01a2bce5-3720-7930-b3b0-5af77f8f41ee?poll=true
- trace_id：`01a2bce5-3720-7930-b3b0-5af77f8f41ee`
- 节点：`LangGraph(success)` → `hitl_1(success)` → `apply(success)` → `hitl_2(interrupted)`

### 第 3 次：再次 `run_ingest_graph(task_id, resume_value={"decision": "ok"})` → 完成

- 任务行：`status=succeeded`，`current_node=verify`
- `progress` 节点：`["intake", "analyze", "propose", "hitl_1", "apply", "hitl_2", "commit", "verify"]`（完整 8 个节点）
- `payload`：`commit_result = {"ok": True, "status": "new", "parent_count": 1, "child_count": 1, "bm25_updated": False}`；`verify_result.ok = True`
- `verify_result.checks`：`pg_found=True`、`pg_md5_match=True`、`pg_parent_count=1`、`pg_child_count=1`、`milvus_ok=True`、`milvus_parent_count=1`、`milvus_child_count=1`、`bm25_checked=False`、`bm25_ok=None`

对应函数卡：

- `hitl_2_node` 恢复后 `decision2=ok` → `commit_node` ✅
- `commit_node` 调 `_commit_document` 写三存储，写 `commit_result` ✅
- `verify_node` / `_verify_document` 核对 PG + Milvus 通过；因未初始化 RagService，BM25 未检查不算失败 ✅

LangSmith trace：

- URL：https://smith.langchain.com/o/54650896-046e-422f-aa57-dc14e638ac54/projects/p/dea5f04f-d474-4a7e-a0eb-7a7bdb968dab/r/01a2bce5-37fa-7052-b562-54c476bed088?poll=true
- trace_id：`01a2bce5-37fa-7052-b562-54c476bed088`
- 节点：`LangGraph(success)` → `hitl_2(success)` → `commit(success)` → `verify(success)`

## 三、异常分支验证（本次未跑，靠单测/上一次真实验收）

| 分支 | 证据 |
|---|---|
| HITL#1 discard → cleanup，不写三存储 | `test_discard_at_hitl_1_does_not_commit`（15/15 内） |
| 非法 decision | `test_invalid_decision_rejected` |
| 提案解析/校验失败重试 | `ProposalTest` 5 条 |
| 注入文档不进 System Prompt、不会自动 commit | `test_injection_prompt_has_delimiters_and_human_data_zone` + `dev_log/261225_阶段8.1_切片1_真实验收.md` 注入测试 |
| 跨进程重启续跑 | `dev_log/261225_阶段8.1_切片1_真实验收.md` 两次 HITL 重启 |
| BM25 增量在 app 已初始化 RagService 时更新 | 同上验收 `bm25_updated=True`、RAG 查询命中 `BM25-9917` |

## 四、关于 Studio（前置已备齐，实际 Studio 走查记入待办 #25）

- 2026-12-28 已补齐前置：
  - `langgraph-cli[inmem]` 0.5.0（`pyproject.toml` dev 依赖）；为满足 `langgraph-api` 的 `structlog<26` 约束，把 `structlog` 从 26.1.0 降到 25.5.0（切片 1 测试 15/15 通过）。
  - `langgraph.json`：图入口 `./agent/subgraphs/ingest/langgraph_entry.py:graph`、依赖 `"."`、env `./.env`。
  - `agent/subgraphs/ingest/langgraph_entry.py`：导出 `graph = build_ingest_graph(checkpointer=None)`（Studio 会自己管理持久化，不挂自定义 checkpointer）。
  - `uv run langgraph validate` 校验通过；`uv run langgraph dev --no-browser --no-reload --port 2024` 约 33 秒后 `/ok` 返回 `{"ok":true}`（图导入约 27 秒，有 startup warning，属于当前导入耗时）。
- Studio 地址：`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`（先起 dev server）。
- 本次验证仍用的是 **LangSmith 平台 trace**（直接跑 `run_ingest_graph` 三次 invoke 并查询 runs 核对）；Studio 交互式走查作为该会话待办 #25 保留。
- Studio 用法、限制和求职场景用法见 `03_LangSmith使用指南.md`。
