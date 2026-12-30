# LangSmith / Studio 使用指南（大白话 + 求职视角）

> 日期：2026-12-28
> 配套：`02_LangSmith实时验证记录.md`、`../面试题卡/阶段8.1_切片1.md`

## 一、一句话理解 LangSmith

LangSmith 就是给你的 **LangGraph / LLM 流程录屏 + 存档** 的网站：跑一次图，它会记下一条 **trace（一次完整运行记录）**；
trace 里面按执行顺序挂着每个节点 / 模型调用的 **run**，点开能看到这一步的：
- **Inputs**：进去时拿到了什么 state / 消息；
- **Outputs**：这一步返回了什么；
- **Metadata / Timing**：耗时、token、模型名、状态（success / interrupted / error）。

它不是代码分析器，不替你回答“这个函数为什么这么设计”；它记录的是**实际跑起来发生了什么**，用来验证你的函数卡、排障、做前后对比。

## 二、本项目的用法（已配置）

### 1. 自动上报 trace

`.env` 已配置：
- `LANGSMITH_TRACING=true`
- `LANGSMITH_API_KEY=...`
- `LANGSMITH_PROJECT=personal-assistant`

只要用项目 venv 跑 `graph.invoke` / `run_ingest_graph`，就会在 LangSmith 的 `personal-assistant` 项目里生成 trace。
本次切片 1 三次 invoke（首次 → confirm #1 → confirm #2）对应三条 trace，链接和逐阶段 state 见 `02_LangSmith实时验证记录.md`。

### 2. 打开本地 Studio 逐节点点着看（前置已备齐，待实际跑）

项目根已准备：
- `langgraph.json`（声明依赖 `"."`、图入口 `./agent/subgraphs/ingest/langgraph_entry.py:graph`、`.env`）
- `agent/subgraphs/ingest/langgraph_entry.py`（仅导出模块级 `graph = build_ingest_graph(checkpointer=None)`，不挂检查点，Studio 自己管持久化）
- `scripts/studio_seed_task.py`（准备种子任务：写 MinIO staging + PG agent_tasks，输出 Studio 初始 state JSON）
- 依赖：`langgraph-cli[inmem]` 0.5.0（在 `[dependency-groups] dev`）

先准备种子任务（单独跑，跑完退出，再起 server；避免两个重导入进程同时占内存）：

```bash
cd /root/assistant/personal_assistant
uv run python scripts/studio_seed_task.py
```

stdout 会输出纯 JSON（可直接贴进 Studio 的 Input），同时保存到 `/tmp/studio_seed.json`；stderr 会打印 `task_id` 和 `object_key`（清理时要用）。

启动：

```bash
uv run langgraph dev --no-browser --no-reload --port 2024
```

- 参数简讲：`dev` 启动本地 LangGraph Agent Server；`--no-browser` 不自动弹浏览器；`--no-reload` 关闭改代码自动重载（避免重导入等 30 秒 / 丢内存线程状态）；`--port 2024` 固定端口，和 Studio 的 `baseUrl` 对上。
- 第一次启动要导入项目依赖，约 **30 秒**；日志出现 `Application started up` 后访问 `http://127.0.0.1:2024/ok` 返回 `{"ok":true}`。
- Studio 地址（日志会打印）：`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`
- 在 Studio 里选图 `ingest`，把种子 JSON 贴进 Input 运行；HITL#1 提交 `{"decision": "ok"}`，HITL#2 再提交一次 `{"decision": "ok"}`。

**注意**：Studio 直接调用图本身（不走 `app.py` 的 `prepare_upload`/`_start_ingest_thread`）。要在 Studio 里跑通 `intake/analyze`，需要先有：
1. MinIO staging 里存在 `staging/...` 文件；
2. 传进去的初始 state 至少有 `task_id`、`staging_key`、`filename`、`file_type`、`object_key`、`file_md5`、`progress` 等字段；
3. `task_id` 最好先有一条 `agent_tasks` 行，否则节点里的 `_update_task` 只是更新不到行。
这些都由 `scripts/studio_seed_task.py` 准备好。Studio 更适合“看图/看 state 变化”；真实全链路状态仍推荐用 `run_ingest_graph` 跑出来看 trace（本次已做）。

## 三、从求职 / 面试角度怎么用最有效率

不要把 LangSmith 当“截图工具”，把它当**证据链**：

1. **面试讲项目时展示一条完整 trace**
   - 打开 `02_LangSmith实时验证记录.md` 里的 trace 1/2/3：`hitl_1(interrupted)` → 恢复后 `hitl_1(success) → apply → hitl_2(interrupted)` → 恢复后 `hitl_2(success) → commit → verify`。
   - 讲清楚：“为什么三次 invoke 对应三条 trace？因为 `interrupt` 会暂停；每次 confirm 重新 `invoke(Command(resume=...))`，用同一个 `thread_id=task_id` 从检查点恢复。”
   - 这比只背流程图更能证明你真的跑过、真的理解。

2. **排障时先看 trace 再翻日志**
   - 某一步失败：在 trace 里找红色/失败的 run，先看它的 Inputs 是否符合函数卡的预期，再看 Outputs/错误信息。
   - 例：如果 `propose` 卡住，就看 `ChatOpenAI` 子 run 的输入 prompt 和输出 raw JSON，判断是模型输出格式问题还是 `Proposal` 校验问题。
   - 命令行日志只保留 `job_id`/request_id；trace 负责看“数据长什么样”。

3. **回归对比（评测的前身）**
   - 改 prompt / 改切分参数 / 改节点逻辑前后，用同一个文档跑，比较：节点耗时、LLM token、`proposal` 输出、`staging` 数量、`verify` 结果。
   - 后期要做 40 条 RAGAS 对比或 5–10 个文件的灌库评测集时，可以把固定输入变成 LangSmith dataset + experiment（现在先手动跑 trace 对比，别为工具而工具）。

4. **和 Langfuse 的分工**
   - **LangSmith trace**：看 LangGraph 图和节点级 Inputs/Outputs，适合对照函数卡/状态机。
   - **Langfuse**：当前项目里接的是 LLM generation 观测（`invoke_llm` 回调），看模型调用 token/成本/内容更直接。
   - 面试时一句话讲清：“图编排看 LangSmith，模型调用看 Langfuse；两边都接，按问题选工具。”

5. **红线**
   - trace 里别放敏感原文/密钥；验收用测试文档，跑完清理三存储和任务行；
   - 简历/面试只写你真正跑过、能解释的 trace，不写“我接了 LangSmith”却讲不出输入输出怎么定位。
