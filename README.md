# KnowledgeOps-Agent

> 知识库智能体与文档治理平台：文档上传 → 智能灌库（人工确认 HITL）→ 混合检索（BM25 + 向量）→ 意图路由与多步任务编排 → 带引用的回答，附带监控、成本熔断与灾备重建。

**项目定位**：把散落在文件夹里的个人学习笔记和技术方案变成可检索、可追问、可多步编排的知识库。现成聊天工具要么不给引用出处，要么只能单轮检索（回答不了「整理本项目的 RAG 架构并给出学习顺序」这类需要规划的问题）。

**我的角色**：独立完成架构设计、技术选型、核心模块实现与验收、基础设施部署（阿里云 ECS / Docker Compose）、评测与缺陷审查；使用 Claude Code 辅助常规编码与审查，核心模块可讲解、可修改。

**页面入口**：聊天页 `/` · 灌库任务页 `/ingest` · 监控页 `/monitor` · 健康检查 `/api/health` · 运行指标 `/api/metrics` · 成本 `/api/usage`

## Reviewer 从这里看

- 系统架构与取舍：本文「系统架构」+ [`docs/阶段8技术方案.md`](docs/阶段8技术方案.md)
- 核心灌库流程规格：[`docs/阶段8.1_切片2_规格.md`](docs/阶段8.1_切片2_规格.md) · [`docs/阶段8.1_长文档提案_规格.md`](docs/阶段8.1_长文档提案_规格.md)
- 运维与数据一致性：[`docs/runbook.md`](docs/runbook.md)（备份 / 恢复 / 重建 / 对账）
- 评测证据：[`eval_results/ingest_eval/baseline_20261229.md`](eval_results/ingest_eval/baseline_20261229.md) · [`eval_results/ragas_eval/eval_report_20261230_165452.json`](eval_results/ragas_eval/eval_report_20261230_165452.json)
- 面试材料：[`docs/面试题卡/`](docs/面试题卡/)
- 近期开发日志：[`dev_log/`](dev_log/)（历史文档见 [`docs/archive/`](docs/archive/)）

---

## 核心能力

- **智能灌库 Agent（阶段 8.1 核心）**：`intake → analyze → dedup → survey → propose → HITL#1 → apply → HITL#2 → commit → verify` 固定工作流；LangGraph 检查点持久化（PostgresSaver），HITL 跨进程重启可续跑；`agent_tasks` 任务表 + SSE 实时进度。
- **长文档提案 survey 节点**：短/中文档（≤12000 字符）全文直给 propose；长文档按 3000 字分块做 Map 摘要（最多 20 块、均匀抽样）→ 纯代码拼全文导读（≤12000 字符）；图片型/扫描 PDF 判为 `no_text` 并建议 OCR。
- **内容去重 + 同名 upsert**：`file_md5` 管同一路径内容版本，`content_hash`（解析后纯文本 SHA-256）管跨文件名重复；重复内容 `skipped`、同名不同内容更新原文档、新文档新增；PG 部分唯一索引做并发兜底。
- **混合检索 + 父子分块**：BM25（jieba）与 BGE 向量并行，RRF 融合；子块（512 字）召回，命中后回溯父块（2048 字）给 LLM。
- **多分支 LangGraph Agent**：意图五分类（`general_chat` / `use_tool` / `inspire` / `task` / `unclear`），覆盖工具循环、Plan-and-Execute（规划→执行⇄重规划→汇总）、灵感发散-收敛。
- **长期记忆**：`memory/MEMORY.md` 用户画像，对话结束由 LLM 输出 JSON patch，代码层合并去重 + 原子写盘。
- **成本与预算**：每次 LLM 调用记账到 PG `llm_usage`；日预算 2 元（告警 + 熔断）、月告警阈值 60 元（`/monitor` 红色提示 + `/api/health` 的 `llm_budget` 检查项）；价格区分 DeepSeek 缓存命中/未命中/输出三档。
- **可观测**：结构化 JSON 日志（logs/app.log 按天轮转）+ request_id/job_id 关联 + Langfuse Cloud 可选接入 + trace 聚合 + 七项依赖健康检查（PG / Milvus / MinIO / LLM / Embedding / Checkpointer / LLM 预算）。
- **数据安全**：PG + MinIO 定时备份上传 OSS；`rebuild_index.py` 从 MinIO 原文 + PG 台账重建 Milvus；`reconcile_ledger.py` 对账 PG 台账与 Milvus 实际块数。
- **工程质量**：离线 mock 单测 + 灌库真实评测集（10 文件，人工评分 + token/成本对比）+ 两轮真实灾备演练。

---

## 系统架构

```mermaid
flowchart TB
    subgraph CLIENT["浏览器"]
        UI["static/index.html<br/>聊天 + 知识库"]
        ING["static/ingest.html<br/>上传 / 任务进度 / 两次 HITL"]
        MON["static/monitor.html<br/>健康 / trace / 成本"]
    end

    subgraph API["FastAPI :1000 — app.py"]
        CHAT["POST /chat · /chat/graph"]
        DOCS["/api/documents/*"]
        TASK["/api/ingest/tasks/* + SSE"]
        OBS["/api/health · /api/metrics · /api/usage · /monitor"]
    end

    subgraph AGENT["LangGraph Agent — agent/"]
        IR["intent_route"]
        TE["tool_execute（BOUND 安检 + 预算循环）"]
        TP["task_planner → step_executor ⇄ replan → aggregate"]
        INS["inspire_diverge → inspire_converge"]
        RS["result_synthesis → memory_update"]
        SUBS["ingest 子图<br/>intake→analyze→dedup→survey→propose<br/>→HITL#1→apply→HITL#2→commit→verify"]
    end

    subgraph RAGP["RAG — rag/"]
        PIPE["BM25 + 向量 → RRF 融合 → 可选重排 → 父块回溯"]
        IDX["indexer + 4 种解析器 + 父子分块"]
    end

    subgraph STORE["三存储"]
        PG[("PostgreSQL :15433<br/>sessions/messages/documents/agent_tasks/llm_usage")]
        MV[("Milvus :19530<br/>parent_chunks + child_chunks")]
        MN[("MinIO :9000<br/>原始文件 + staging")]
        ETCD[("etcd :2379")]
    end

    subgraph EXT["外部服务"]
        LLMAPI["DeepSeek API"]
        EMBAPI["SiliconFlow BGE"]
        WEBAPI["Exa / Tavily"]
        OSS["阿里云 OSS（备份）"]
        LF["Langfuse Cloud（可选）"]
    end

    UI --> CHAT
    ING --> TASK
    MON --> OBS
    CHAT --> IR
    IR --> TE --> RS
    IR --> TP --> RS
    IR --> INS --> RS
    TASK --> SUBS
    TE --> PIPE
    TP --> PIPE
    TP --> WEBAPI
    CHAT --> PIPE
    DOCS --> IDX --> MN
    IDX --> MV
    IDX --> PG
    PIPE --> MV
    PIPE --> LLMAPI
    SUBS --> IDX
    SUBS --> PG
    SUBS --> MN
    RS --> PG
    RS --> LLMAPI
    AGENT --> LF
    PG -.备份.-> OSS
    MN -.备份.-> OSS
    MV --> ETCD
```

### 灌库子图（阶段 8.1）

```text
START
  → intake    校验 + staging 落 MinIO + 建 agent_tasks 任务
  → analyze   下载原文→解析纯文本→content_hash→统计→4000 字预览
  → dedup     content_hash 重复→skipped(END)；同名→updated；否则 new
  → survey    ≤12000 字→全文；>12000→Map-Reduce 全文导读；无文字→no_text
  → propose   一次 LLM 生成 Proposal（标题/分类/标签/摘要/是否入库/切分参数）
  → hitl_1    ⏸ 人工确认（可逐字段编辑 proposal_patch，Pydantic 校验）
  → apply     重新解析 + 按最终提案切分父子块（不写三存储）
  → hitl_2    ⏸ 二次确认（只读，显示 new/updated 与目标 object_key）
  → commit    写 MinIO + Milvus + PG + BM25 增量（先写新再删旧，失败补偿）
  → verify    核对 PG 台账 / Milvus 计数 / content_hash / BM25，通过删 staging
```

---

## 技术栈

| 类别 | 技术选型 |
|------|----------|
| 后端 | Python 3.12 · FastAPI · Uvicorn · uv |
| Agent 编排 | LangGraph（StateGraph / Command / interrupt HITL / PostgresSaver 检查点）· LangChain Core |
| LLM | DeepSeek API（OpenAI 兼容），单例 + tenacity 重试 + 超时 + 降级 + 成本熔断 |
| 向量检索 | Milvus Standalone 2.4.0 · 父子双 Collection · IVF_FLAT · 内积 IP |
| 关键词检索 | BM25（jieba 分词 + rank-bm25）+ RRF（k=60） |
| Embedding / 重排 | BGE-large-zh-v1.5（SiliconFlow API 默认 / 本地模式可选）；bge-reranker 默认关闭 |
| 存储 | PostgreSQL 16 · MinIO · Milvus + etcd |
| 文档解析 | PyMuPDF4LLM（PDF→Markdown）· markitdown（DOCX→Markdown）· 自写 MD/TXT |
| 可观测 | structlog JSON 日志 · 自研 trace/metrics/health · Langfuse Cloud（可选）· LangSmith（可选） |
| 部署 | Dockerfile + Docker Compose（PG / MinIO / Milvus / etcd / app） |
| 评估 | `scripts/eval_ingest.py` 灌库评测集 · RAGAS 回答质量评估 |

---

## 快速开始

### 环境要求

- Docker + Docker Compose（Linux；compose 使用 `network_mode: host`）
- DeepSeek API Key（必需）
- SiliconFlow API Key（Embedding 默认 API 模式，必需）
- Exa / Tavily（可选，联网搜索）

### 方式一：Docker 一条命令启动（推荐）

```bash
cd personal_assistant
cp .env.example .env            # 首次：填入 DEEPSEEK_API_KEY、EMBEDDING_API_KEY
docker compose up -d --build    # 一条命令：构建 app + 启动 etcd/minio/milvus/postgres/app
docker compose ps               # 确认 5 个容器 healthy
```

启动后访问：

| 页面 / 接口 | 地址 |
|---|---|
| 聊天界面 | http://localhost:1000/ |
| 灌库任务页 | http://localhost:1000/ingest |
| 监控仪表盘 | http://localhost:1000/monitor |
| 健康检查 | http://localhost:1000/api/health |
| 成本预算 | http://localhost:1000/api/usage |

> **关于 app 镜像**：Dockerfile 只安装 API 模式运行时依赖，**跳过** torch / CUDA / sentence-transformers / transformers / datasets / ragas 等本地模型与离线评估重依赖（pandas 保留，因为 pymilvus 导入时会用到）（默认 `EMBEDDING_MODE=api`、`USE_RERANK=false` 不需要它们），避免镜像膨胀到数 GB。需要本地 BGE / 重排或跑 RAGAS 评估时，请用方式二在宿主机执行 `uv sync`。  
> 端口可用 `APP_PORT=8080 docker compose up -d --build` 覆盖；容器内 `network_mode: host` 通过 `127.0.0.1:15433/9000/19530` 访问同机容器服务。

### 方式二：本地开发（uv + 基础设施容器）

```bash
uv sync                                 # 安装完整依赖（含本地模型 / 评估）
docker compose up -d etcd minio milvus postgres
cp .env.example .env                    # 填入 API Key
uv run app.py                           # 启动 FastAPI，默认 0.0.0.0:1000
```

### 常用环境变量

| 变量 | 说明 |
|------|------|
| `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` | LLM（必需） |
| `EMBEDDING_MODE` | `api`（默认）/ `local` |
| `EMBEDDING_API_KEY` / `EMBEDDING_API_MODEL` | API 模式向量化（默认 BAAI/bge-large-zh-v1.5） |
| `APP_HOST` / `APP_PORT` | Web 监听地址 / 端口（默认 `0.0.0.0` / `1000`） |
| `PG_HOST` / `PG_PORT` / `PG_DATABASE` / `PG_USER` / `PG_PASSWORD` | PostgreSQL（默认 `127.0.0.1:15433`） |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET` | MinIO（默认 `127.0.0.1:9000`） |
| `MILVUS_HOST` / `MILVUS_PORT` / `MILVUS_DB_NAME` | Milvus（默认 `127.0.0.1:19530`） |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_BASE_URL` | 可选，Langfuse 链路追踪 |
| `OSS_ENDPOINT` / `OSS_BUCKET` | 可选，备份上传 OSS（AK/SK 在 ossutil 配置） |
| `USE_RERANK` / `RETRIEVAL_TOP_K` / `RERANK_TOP_N` | 重排与检索参数 |

完整模板见 `.env.example`。预算常量（日 2 元熔断 / 月 60 元告警）在 `agent/llm_usage.py`。

---

## API 一览

### 聊天与会话

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 直调或 RAG 聊天（`use_rag` / `stream`） |
| `POST` | `/chat/graph` | Agent 编排，SSE 事件（`meta`/`plan`/`sources`/`delta`/...） |
| `GET/POST/DELETE/PUT` | `/sessions...` | 会话列表、创建、删除、重命名、历史消息 |

### 知识库与灌库

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/documents/upload` | 旧同步上传路径（解析→分块→入库） |
| `GET` / `DELETE` | `/api/documents` / `/api/documents/{object_key:path}` | 文档列表 / 三存储删除 |
| `POST` | `/api/ingest/tasks` | 创建灌库智能体任务（上传到 staging） |
| `GET` | `/api/ingest/tasks` / `/api/ingest/tasks/{task_id}` | 任务列表 / 单个任务状态与提案 |
| `POST` | `/api/ingest/tasks/{task_id}/confirm` | HITL 确认：`ok` / `discard`，HITL#1 可带 `proposal_patch` |
| `GET` | `/api/ingest/tasks/{task_id}/events` | 任务进度 SSE |
| `GET` | `/ingest` | 灌库任务页面 |

### 可观测与运维

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 七项检查：postgresql/milvus/minio/llm/embedding/checkpointer/llm_budget |
| `GET` | `/api/metrics` | trace 聚合（最近运行、意图分布、planning 指标） |
| `GET` | `/api/usage?days=7` | 今日/本月成本 + 预算状态 + 按天用量（最多 30 天） |
| `GET` | `/monitor` | 监控仪表盘（健康、trace、LLM 成本面板） |

---

## 测试与评估

```bash
# 离线单测 / Mock（不连外部服务）
PYTHONPATH=. uv run python test/ingest_survey_test.py     # 长文档 survey（55 项）
PYTHONPATH=. uv run python test/ingest_slice1_test.py     # 灌库切片 1（15 项）
PYTHONPATH=. uv run python test/ingest_slice2_test.py     # 灌库切片 2（34 项）
PYTHONPATH=. uv run python test/eval_ingest_test.py       # 评测脚本纯函数（16 项）
PYTHONPATH=. uv run python test/cost_budget_test.py       # 成本预算/健康检查（37 项）
PYTHONPATH=. uv run python test/db_pool_test.py           # db 连接池（22 项）
PYTHONPATH=. uv run python test/llm_usage_test.py         # LLM 记账（49 项）
PYTHONPATH=. uv run python test/ragas_eval_test.py        # RAGAS 扩评估纯函数（11 项）
PYTHONPATH=. uv run python test/health_checkpointer_test.py
PYTHONPATH=. uv run python test/indexer_update_test.py
PYTHONPATH=. uv run python test/backfill_content_hash_test.py
PYTHONPATH=. uv run python test/reconcile_ledger_test.py
# 其它：bound / app_upload / agent_context / agent_plan / agent_loop / agent_inspire / checkpointer

# 灌库评测集（真实 PG/MinIO/Milvus/LLM）
PYTHONPATH=. uv run python scripts/eval_ingest.py --compare eval_results/ingest_eval/baseline_20261229.json

# RAGAS 40 条中文扩评估（需完整依赖，宿主机执行）
uv run python -m rag.evaluate --generate --generate-only   # 从 Milvus 父块生成 eval_results/ragas_eval/testset_40.json
uv run python -m rag.evaluate --testset eval_results/ragas_eval/testset_40.json \
  --output-dir eval_results/ragas_eval --limit 2           # 2 条小样验收
uv run python -m rag.evaluate --testset eval_results/ragas_eval/testset_40.json \
  --output-dir eval_results/ragas_eval                     # 复用缓存回答，跑完整 40 条
```

**评估基线（2026-12-30）**：

| 评测集 | 样本数 | 忠实度 | 上下文召回率 | 上下文精确率 | 答案相关性 | 来源文档命中率 |
|--------|-------|--------|-------------|-------------|-----------|---------------|
| 旧英文基线（`eval_results/eval_report_20260705_131252.json`） | 4 | 0.811 | 0.500 | 0.375 | 0.338 | — |
| 中文扩评估（`eval_results/ragas_eval/eval_report_20261230_165452.json`） | 40 | 0.858（有效 39） | 0.850 | 0.825 | 0.645 | 1.000（40/40） |

> 两套测试集题目不同，**不能直接比较涨跌**；中文 40 条基线用于后续改检索 / Prompt 后回归对比。来源命中为文档级（期望来源文档是否在 top-5 中），不等于父块命中。

灌库评测基线：10 文件（2 succeeded / 7 discarded / 1 skipped），人工评分元数据均分 4.00；长文档 survey 后每篇 6–11 次 LLM 调用、成本约 0.045–0.091 元，短文档 1 次调用约 0.002–0.004 元。

---

## 项目结构

```text
personal_assistant/
├── app.py                      # FastAPI 入口：聊天 / RAG / Agent / 灌库任务 / 可观测
├── db.py                       # PG 台账 + psycopg2 连接池（ThreadedConnectionPool）
├── logging_setup.py            # structlog JSON 日志 + request_id / job_id
├── Dockerfile / .dockerignore  # 应用镜像（API 模式轻量依赖）
├── docker-compose.yml          # etcd + MinIO + Milvus + PostgreSQL + app
├── pyproject.toml / uv.lock
├── .env.example
│
├── agent/
│   ├── main_graph.py           # 主图（意图路由 / 工具循环 / 任务规划 / 灵感）
│   ├── checkpointer.py         # PostgresSaver + psycopg3 连接池
│   ├── llm_setting.py          # LLM 单例 + 重试 + 超时 + 降级
│   ├── llm_usage.py            # token 记账 + 日 2 元熔断 + 月 60 元告警
│   ├── langfuse_setup.py       # Langfuse Cloud 可选接入
│   ├── health.py / metrics.py / trace.py
│   ├── task_store.py           # agent_tasks 表（状态/进度/提案/结果）
│   ├── bound.py / context_budget.py
│   ├── task_*.py / inspire_*.py / router.py
│   ├── nodes/                  # load_context / result_synthesis / memory_update
│   ├── tools/                  # rag_search / exa_search / tavily_search
│   └── subgraphs/ingest/       # state.py（Proposal/ChunkSurvey）/ nodes.py / graph.py
│
├── rag/
│   ├── config.py / indexer.py / rag_service.py / evaluate.py / embedding.py
│   ├── parser/                 # PDF(PyMuPDF4LLM) / DOCX(markitdown) / Markdown / Text
│   ├── chunker/                # semantic_splitter + parent_child_builder
│   ├── storage/                # MinIO + Milvus 父子双集合
│   └── retrieval/              # BM25 + 向量 + RRF
│
├── static/                     # index.html / ingest.html / monitor.html
├── scripts/
│   ├── eval_ingest.py          # 灌库评测（10 文件，真实三存储 + LLM）
│   ├── backup.py / rebuild_index.py / reconcile_ledger.py
│   ├── backfill_content_hash.py
│   ├── seed_knowledge_base.py / diary.py / snapshot.py
├── test/                       # 离线 mock 单测 + 黄金路径
├── docs/                       # 核心方案 / 规格 / runbook / 面试题卡（历史文档在 docs/archive/）
├── dev_log/                    # 近期开发日志样例（完整历史本地归档）
├── eval_results/               # 灌库评测 / RAGAS 评估结果
├── logs/                       # 运行日志（本地生成，不入库）
└── memory/MEMORY.md            # 运行时生成的用户记忆（本地生成，不入库）
```

---

## 开发进度与路线图

```text
✅ 阶段 5    RAG 全链路（解析 / 父子分块 / 混合检索 / RAGAS）
✅ 阶段 5.5  SQLite → PostgreSQL
✅ 阶段 6    Agent 骨架 + 记忆 + Harness + 多轮 loop + 灵感引擎
✅ 阶段 7    灌库 E2E + Plan-and-Execute + 上下文工程 + 可观测 + 展示层
✅ 阶段 7 审查缺陷修复（P0 / 批 A-D / RAG&Web P1×8）
✅ 8.0a      检查点 PostgresSaver + 成本熔断 + 主图清理
✅ 8.0b      结构化日志基线 + Langfuse
✅ 8.0c      备份/重建脚本 + 真实恢复演练 + runbook + OSS 异地备份定时任务
✅ 8.1 切片1/2 受控灌库 Agent + 提案编辑 + content_hash 去重 + 同名 upsert（冻结）
✅ #15       灌库评测集 10 文件基线
✅ #18       数据对账（清孤儿 / 回填 content_hash / 重建回写台账 / reconcile）
✅ #19       成本监控补齐：日 2 元熔断 + 月 60 元告警 + /api/usage + db 连接池 + 单条 MD5 查重
✅ #29       长文档 survey 节点（全文 / Map-Reduce 导读 / no_text）
✅ #20(部分) Dockerfile + Docker Compose 一条命令启动 + README 更新
⬜ #20(剩余) 录屏评估、面试准备（RAGAS 40 条扩评估已完成）
```

阶段 8 方案见 [`docs/阶段8技术方案.md`](docs/阶段8技术方案.md)，最新进度见 [`docs/上次会话成果.md`](docs/上次会话成果.md)。

---

## 已知限制

| 限制 | 说明 |
|------|------|
| Agent Graph 非逐 token 流式 | `result_synthesis` 用同步 `invoke()`，后续可升级 `astream` |
| 单 worker 假设 | BM25 索引 / LLM 单例 / 内存任务集合在进程内，不能直接多 worker 横向扩展 |
| BOUND 安全层未完全落地 | 目前为只读/联网工具，写/执行类工具接入前需补真实动作与路径校验（#22） |
| 黄金路径 case 5 | 「记忆读取」被误判为 `rag_search`，已记录 known issue |
| 扫描 PDF 无 OCR | `survey` 会识别 `no_text` 并建议 OCR，不自动 OCR |
| 长文档抽样上限 | >20 块时按 20 块均匀抽样（`sampled=True`），极长文档可能丢局部细节；阈值/块大小是初始经验值，待更多评测标定 |
| Docker 镜像不含本地模型/评估重依赖 | 容器面向 API 模式；本地 BGE / 重排 / RAGAS 用宿主机 `uv sync` |
| OSS 旧备份清理 | 未自动清理 `KEEP_OSS_COPIES`，留待后续 |

---

## 开发文档

- 技术方案：`docs/阶段8技术方案.md`（阶段 5–7 历史方案见 `docs/archive/`）
- 规格与 runbook：`docs/阶段8.1_切片1_规格.md` · `docs/阶段8.1_切片2_规格.md` · `docs/阶段8.1_长文档提案_规格.md` · `docs/阶段8.1_RAGAS扩评估_规格.md` · `docs/runbook.md`
- 代码审查：`docs/archive/审查报告_阶段7_agent层.md` · `docs/archive/审查报告_阶段7_rag_web层.md`
- 开发日志：`dev_log/`（保留近期样例；完整历史本地归档）
- 当前动态状态：`docs/上次会话成果.md` · 待办：`docs/待办清单_20261225.md`
