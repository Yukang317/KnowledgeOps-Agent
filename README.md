# 个人 AI 助理（Personal Assistant）

**它是什么**：一个从零手写的个人知识库 Agent。上传文档 → 中文提问 → 它会判断意图、拆解多步任务、在自己的知识库里做混合检索，最后给出**带引用溯源**的回答。

**解决什么问题**：作者两年的学习笔记（64 篇开发日志 + 十余份技术方案）散在文件夹里，靠文件名和全文搜索根本找不回来。现成工具要么不给出处（不敢信），要么只能单轮检索（回答不了「把本项目的 RAG 架构整理出来并给我学习顺序」这种需要多步编排的问题）。

**规模**：`agent/` + `rag/` 共 9,339 行 Python，`app.py` 801 行，前端 2,397 行单文件 HTML/JS；4 个 Docker 容器在阿里云 ECS（3.5GB 内存）上连续运行 3 个月；`logs/agent_trace.jsonl` 里有 35 次真实运行、145 条结构化事件。

**入口**：聊天页 `/` · 监控页 `/monitor` · 健康检查 `/api/health` · 运行指标 `/api/metrics`

---

## 核心能力

| 能力 | 说明 | 代码位置 |
|------|------|----------|
| **Plan-and-Execute 任务规划** | LLM 生成多步计划 → 逐步执行工具 → 重规划纠偏 → 结构化汇总 | `agent/task_planner.py` 等 4 个节点 |
| **RAG 知识库** | 上传 → MD5 去重 → 语义 + 父子分块 → 混合检索（BM25 + 向量 RRF）→ 可选重排 → 父块回溯 → 引用溯源 | `rag/` |
| **灵感引擎** | 发散出多条查询 → 并行搜索 → 收敛合成跨界思路 | `agent/inspire_diverge.py` / `inspire_converge.py` |
| **文件式记忆** | `memory/MEMORY.md` 持久画像，超预算才走 LLM 摘要（不粗暴截断） | `agent/nodes/memory_update.py` |
| **上下文工程** | memory / history / tool 三区字符预算，按意图动态分配（task 模式 tool 区占 70%） | `agent/context_budget.py` |
| **deny-first 安全边界** | 工具执行前过确定性安检：动作黑名单 + 路径黑名单，LLM 可以犯错但错误落不了地 | `agent/bound.py` |
| **双层可观测** | 本地 `logs/agent_trace.jsonl` + LangSmith（可选）+ `/monitor` 仪表盘 | `agent/trace.py` / `metrics.py` / `health.py` |
| **RAGAS 评估** | 忠实度 / 上下文召回 / 上下文精确 / 答案相关度，中文字段报告 | `rag/evaluate.py` |
| **检索空结果诚实降级** | 检索不到就直接说「没有」，不调 LLM，避免拿空上下文编造 | `rag/rag_service.py` `NO_RESULT_ANSWER` |

---

## 架构总览

```mermaid
flowchart TB
    subgraph CLIENT["浏览器"]
        UI["static/index.html<br/>聊天 + 知识库 + 模式徽章"]
        MON["static/monitor.html<br/>trace 与 planning 指标"]
    end

    subgraph API["FastAPI :1000 — app.py"]
        CHAT["POST /chat<br/>直调 LLM 或 RAG，SSE"]
        GRAPH["POST /chat/graph<br/>Agent 编排，SSE"]
        DOCS["/api/documents/*<br/>上传 / 列表 / 删除"]
        OBS["/api/health · /api/metrics · /monitor"]
    end

    subgraph AGENT["LangGraph Agent — agent/"]
        LC["load_context<br/>PG 历史 + MEMORY.md + 三区预算"]
        IR["intent_route<br/>LLM 五分类，解析失败兜底 general_chat"]
        TE["tool_execute<br/>BOUND 安检 + while 循环"]
        TP["task_planner → step_executor ⇄ replan → aggregate"]
        INS["inspire_diverge → inspire_converge"]
        RS["result_synthesis"]
        MU["memory_update<br/>超预算才 LLM 摘要写盘"]
    end

    subgraph RAGP["RAG 检索管线 — rag/"]
        PIPE["BM25 + 向量 → RRF 融合 → 可选重排 → 父块回溯"]
    end

    subgraph STORE["三存储"]
        PG[("PostgreSQL :15433<br/>sessions / messages / documents")]
        MV[("Milvus :19530<br/>parent_chunks + child_chunks")]
        MN[("MinIO :9000<br/>原始文件")]
        ETCD[("etcd :2379<br/>Milvus 元数据协调")]
    end

    subgraph EXT["外部 API"]
        LLMAPI["DeepSeek 对话"]
        EMBAPI["SiliconFlow BGE-large-zh-v1.5 向量化"]
        WEBAPI["Exa / Tavily 联网搜索"]
    end

    UI --> CHAT
    UI --> GRAPH
    UI --> DOCS
    MON --> OBS
    GRAPH --> LC
    LC --> IR
    IR --> TE
    IR --> TP
    IR --> INS
    IR --> RS
    TE --> RS
    RS --> MU
    TP --> MU
    INS --> MU
    TE --> PIPE
    TP --> PIPE
    TE --> WEBAPI
    CHAT --> PIPE
    DOCS --> MN
    DOCS --> MV
    DOCS --> PG
    PIPE --> MV
    PIPE --> LLMAPI
    PIPE --> EMBAPI
    LC --> PG
    MU --> PG
    MU --> MEMFILE["memory/MEMORY.md"]
    MV --> ETCD
    MV --> MN
    RS --> LLMAPI
```

### Agent 主图

```
START
  → load_context（PG 历史 + MEMORY.md + 三区预算）
  → intent_route（LLM 五分类：general_chat / use_tool / inspire / task / unclear）
      ├─ general_chat → result_synthesis → memory_update → END
      ├─ use_tool     → tool_execute（BOUND 安检 + while 循环）→ result_synthesis → memory_update → END
      ├─ inspire      → inspire_diverge → inspire_converge → memory_update → END
      └─ task         → task_planner → task_step_executor ⇄ task_replan → task_aggregate → memory_update → END
```

`unclear` 与所有解析异常都 fallback 到 `general_chat`，宁可自然对话也不强行分类。

---

## RAG 检索流程

```mermaid
flowchart TB
    Q["用户提问"]
    BM["BM25 关键词检索<br/>jieba 分词，top_k=10"]
    VS["向量检索<br/>BGE 1024 维，Milvus IVF_FLAT，内积 IP"]
    RRF["RRF 文档级融合<br/>rrf_score = Σ 1/(k + rank)，k=60"]
    SW{"USE_RERANK"}
    CE["bge-reranker-large 交叉编码重排<br/>兜底：向量第 1 名强制保留"]
    TOPN["直接取前 RERANK_TOP_N=5"]
    EMPTY{"命中是否为空"}
    HONEST["诚实降级：跳过 LLM<br/>直接回复知识库中没有检索到相关内容"]
    CTX["拼 context：优先父块 2048 字<br/>无父块降级用子块 512 字"]
    GEN["DeepSeek 生成<br/>SSE 先推 sources 再逐段推 delta"]
    CITE["前端引用卡片<br/>doc_name / doc_type / 两通道 rank 与 score"]

    Q --> BM
    Q --> VS
    BM --> RRF
    VS --> RRF
    RRF --> SW
    SW -->|"true"| CE
    SW -->|"false 默认"| TOPN
    CE --> EMPTY
    TOPN --> EMPTY
    EMPTY -->|"是"| HONEST
    EMPTY -->|"否"| CTX
    CTX --> GEN
    GEN --> CITE
```

融合键是 `doc_id`（MinIO object_key），因为 BM25 用 `chunk_index`（数组位置）、向量用 `chunk_id`（业务 ID），两者无法直接对应；同一文档命中多个 chunk 时取最佳排名。

---

## 关键工程决策

| 决策 | 备选方案 | 为什么选它 | 代价 |
|------|----------|------------|------|
| **父子分块**：父 2048/128 + 子 512/64，先按 Markdown 标题与段落语义切分 | 单一固定大小分块；只做语义分块不分父子 | 512 字子块做向量匹配，命中精度高；命中后按 `parent_id` 回溯 2048 字父块喂给 LLM，上下文不碎。固定分块会在句子中间切断导致语义碎片化（`docs/阶段5技术方案.md` 5.2） | Milvus 要维护 `parent_chunks` / `child_chunks` 两个集合，索引和存储成本翻倍；灌库多一次切分；父块缺失时 `_build_context()` 只能降级用子块，上下文质量下降 |
| **RRF 融合**（k=60）而非加权求和 | `α·BM25 + (1-α)·向量` 加权求和 | BM25 分数在 0~几十、向量内积在 0~1，尺度不可比：加权求和必须先归一化，且 α 要针对每个语料重新调。RRF 只看排名 `Σ 1/(k+rank)`，无量纲、免调参，k=60 取自 SIGIR 2009 原论文（`rag/retrieval/rrf_fusion.py` 模块注释） | 丢掉分数强度信息——「断层第一」和「勉强第一」在 RRF 里同权；本实现是**文档级**融合，同一文档的多个 chunk 被压成一个最佳排名，chunk 级差异看不见了 |
| **Plan-and-Execute** 而非 ReAct 单轮工具 | ReAct（思考→行动→观察→再思考）；沿用已有的 `tool_execute` while 循环 | 原 `tool_execute` 只能围绕同一个问题反复调**同一个**工具，表达不了「先查知识库 → 再搜外网 → 最后汇总成学习计划」这种有序多步流程。规划与执行解耦后，步骤列表可直接推给前端做进度卡片，trace 也能统计 planning 成功率与平均步数（`docs/阶段7.1技术方案.md` 二、三节）。⚠️ 与 ReAct 的量化对比未做 → **待作者补充** | 每个 task 多一次 LLM 规划调用（延迟 + 成本）；计划一次性生成，只能靠 `task_replan` 事后纠偏；LLM 返回 JSON 必须带容错解析；`max_steps` 预算限制了任务复杂度上限 |
| **自建 Milvus Standalone** 而非托管向量库 | ChromaDB（阶段 5 实际对比过的备选）；Zilliz Cloud / Pinecone 等托管服务 | 相比 ChromaDB：支持标量过滤、父子双集合、后续多模态扩展，且作者在 MilDoc 项目已有部署运维经验（`docs/阶段5技术方案.md` 二、技术选型）。⚠️ 托管向量库在 docs 里从未评估过，「自建 vs 托管」的成本/运维权衡 → **待作者补充** | etcd + MinIO + Milvus 三个容器常驻，吃掉 ECS 3.5GB 内存的大头——这正是 `EMBEDDING_MODE` 默认走 API 而不是本地 BGE 的直接原因；Milvus 冷启动 30–60 秒，且需要 `seccomp:unconfined` 才能跑起来 |
| **deny-first 安全边界**（`agent/bound.py`） | 只靠 System Prompt 约束 LLM；allow-list 白名单 | 工具名和参数都是 LLM 生成的，不可信。`check_bound()` 是纯确定性代码，在每次工具执行前先过 `NEVER_DO` 动作黑名单（删文件、执行 shell、改系统配置）+ `DANGER_ZONES` 路径黑名单（`*.env` / `*.key` / `/etc/*` / `data/*` / `备份/*`）。设计借鉴 Claude Code 的 deny-first 和 Codex 的 DANGER_ZONES / IRON_LAWS（`agent/bound.py` 模块注释） | 黑名单天然不完备，新增工具必须手工登记 BOUND 分类，漏登记等于放行；`NEVER_DO` 里写了「发送HTTP请求」，导致联网工具反而要映射成「网络搜索」才能绕过自己的规则，分类和文案耦合脆弱；当前对 `target` 直接 `fnmatch`，路径规范化缺失（见「已知限制」） |
| **Embedding 默认走 API**，模型仍是 BGE-large-zh-v1.5 | 本地加载 BGE-large-zh-v1.5（1024 维，约 1.3GB） | ECS 只有 3.5GB 内存，本地加载 BGE 会和 Milvus 抢内存直到 OOM。SiliconFlow 提供同一个模型、同样 1024 维，`EMBEDDING_MODE` 切换零迁移成本（`rag/config.py` 第 32–35 行注释） | 灌库和每次检索都多一跳网络往返；查询文本要出站到第三方；`local` 模式代码保留但在 ECS 上实际不可用 |
| **MemorySaver 进程内 checkpoint** | LangGraph PostgresSaver 持久化 | 阶段 6 的目标是先把编排链路跑通，进程内存档零依赖、一行代码就能用（`agent/main_graph.py` `graph.compile(checkpointer=MemorySaver())`） | 服务一重启，全部会话存档丢失。阶段 8.0a 第一件事就是换掉它——带人工确认的灌库任务可能停几十分钟等用户回来，撑不住重启 |

---

## 三存储协作

| 存储 | 端口 | 职责 | 关联键 |
|------|------|------|--------|
| **MinIO** | 9000（控制台 9001） | 原始文档：PDF / DOCX / MD / TXT，单文件上限 50MB | `object_key` |
| **Milvus** | 19530 | 向量索引 + chunk 文本，父子双集合，IVF_FLAT + IP 度量 | `child_id` / `parent_id` |
| **PostgreSQL** | 15433 | `sessions` / `messages` / `documents` 三张表 | `doc_id` / `session_id` |
| **etcd** | 2379 | Milvus 的元数据协调，Standalone 模式下也必须有 | — |

**为什么不合并**：语义相似搜索 PostgreSQL 的 `LIKE` 做不到；文档的上传时间、分类、外键关系 Milvus 不管；原始 PDF 那两个都不存。删一个文档要三处协同清理。

**设计副产品**：Milvus 里的向量全部是从 MinIO 原始文件重新算出来的，所以备份时**不需要备份体积最大的向量数据**——只要原始文件和 PG 元数据还在，向量随时可重建。

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 后端 | FastAPI + Uvicorn · Python 3.12 · uv |
| Agent | LangGraph · LangChain · MemorySaver checkpoint |
| LLM | DeepSeek API（OpenAI 兼容），temperature 0.1 |
| 向量库 | Milvus Standalone 2.4.0 · IVF_FLAT · 度量 IP（BGE 已 L2 归一化，等价余弦但少一次模长除法） |
| 对象存储 | MinIO（S3 兼容） |
| 关系库 | PostgreSQL 16 |
| Embedding | BGE-large-zh-v1.5（1024 维）· SiliconFlow API / 本地双模式 |
| 检索 | BM25（jieba + rank-bm25）+ 向量 → RRF(k=60) → bge-reranker-large（默认关） |
| 分块 | 语义切分 · 父块 2048/128 · 子块 512/64 |
| 评估 | RAGAS（faithfulness / context_recall / context_precision / answer_relevancy） |
| 可观测 | 本地 JSONL trace · LangSmith（可选）· `/monitor` |
| 前端 | 单文件 HTML/CSS/JS · marked + DOMPurify（本地托管，不走 CDN） |
| 部署 | Docker Compose（etcd + MinIO + Milvus + PostgreSQL） |

---

## 快速开始

### 环境要求

- Python 3.12+、[uv](https://github.com/astral-sh/uv)、Docker + Docker Compose
- DeepSeek API Key（必需）
- SiliconFlow API Key（Embedding 默认走 API，必需；除非改用本地模式）
- Exa / Tavily API Key（可选，不配则联网搜索工具不可用）

### 1. 安装依赖

```bash
cd personal_assistant
uv sync
```

### 2. 启动基础设施

```bash
docker compose up -d
docker compose ps   # 确认 etcd / minio / milvus / postgres 均为 healthy
```

| 服务 | 地址 | 默认凭证 |
|------|------|----------|
| PostgreSQL | `localhost:15433` | `postgres` / `postgres` |
| MinIO API | `localhost:9000` | `minioadmin` / `minioadmin` |
| MinIO 控制台 | `http://localhost:9001` | 同上 |
| Milvus | `localhost:19530` | — |
| etcd | `localhost:2379` | — |

> etcd / MinIO / Milvus 三个容器用的是 `network_mode: host`，端口直接落在宿主机；只有 PostgreSQL 走端口映射 `15433:5432`。

### 3. 配置环境变量

项目**还没有 `.env.example`**，请自己建一个 `.env`（变量名以 `rag/config.py` 为准）：

```bash
# LLM（必需）
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat

# Embedding（默认 api 模式，ECS 内存扛不住本地 BGE）
EMBEDDING_MODE=api
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_API_BASE=https://api.siliconflow.cn/v1
EMBEDDING_API_MODEL=BAAI/bge-large-zh-v1.5

# 联网搜索工具（可选）
EXA_API_KEY=
TAVILY_API_KEY=

# 重排（默认 false；开启会下载 ~1.3GB 的 bge-reranker-large）
USE_RERANK=false

# PostgreSQL（不配则用下列默认值）
PG_HOST=127.0.0.1
PG_PORT=15433
PG_USER=postgres
PG_PASSWORD=postgres
PG_DATABASE=personal_assistant

# LangSmith 追踪（可选）
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=lsv2_xxx
# LANGSMITH_PROJECT=personal-assistant
```

### 4. 启动服务

```bash
uv run app.py
```

| 页面 | URL |
|------|-----|
| 聊天界面 | http://localhost:1000/ |
| 监控仪表盘 | http://localhost:1000/monitor |
| 健康检查 | http://localhost:1000/api/health |
| 运行指标 | http://localhost:1000/api/metrics |

> 端口 **1000** 目前硬编码在 `app.py` 的 `uvicorn.run(...)` 里，还没抽成配置项（见「已知限制」）。

### 5.（可选）灌入示例知识库

把 `dev_log/` 和 `docs/` 下的 Markdown 批量入库：

```bash
uv run python scripts/seed_knowledge_base.py --dry-run          # 先看会灌哪些文件
uv run python scripts/seed_knowledge_base.py                    # 真正入库
uv run python scripts/seed_knowledge_base.py --include-discussion  # 额外包含 docs/讨论过程/
```

入库走 MD5 去重：内容没变直接跳过，内容变了先清旧数据再重建索引。

### 6.（可选）跑 RAGAS 评估

```bash
uv run python rag/evaluate.py
# 从 Milvus 取父块 → 自动出题（结果缓存到 eval_results/testset.json）
# → 跑 RagService → 中文字段报告输出到 eval_results/
```

---

## 使用说明

### 三种聊天模式

| 开关组合 | 走的路径 | 行为 |
|----------|----------|------|
| 🧠 智能 **ON** | `POST /chat/graph` | Agent 编排：意图路由 → 工具 / 任务规划 / 灵感发散 |
| 📚 知识库 **ON** | `POST /chat`（`use_rag=true`） | 直调 RAG 管线，SSE 先推引用来源再推正文 |
| 两者都 **OFF** | `POST /chat` | 直调 DeepSeek，无记忆无检索 |

智能模式下前端会展示：**模式徽章**（🎯 任务规划 / 💡 灵感发散 / 🔧 工具调用 / 💬 普通对话）、**规划步骤卡片**（每步 pending / done / failed）、**引用来源卡片**。

### 可用工具

| 工具 | BOUND 分类 | 说明 |
|------|-----------|------|
| `rag_search` | READ_ONLY | 检索本地知识库 |
| `exa_search` | NETWORK | Exa 神经语义搜索，擅长跨领域概念关联，需 `EXA_API_KEY` |
| `tavily_search` | NETWORK | Tavily 实时搜索，擅长最新事实与新闻，需 `TAVILY_API_KEY` |
| `document_search` | READ_ONLY | 注册表里的占位项（`func: None`），**未实现** |

### 示例提问

```
# 任务规划（task）
帮我分步骤整理一下本项目的 RAG 架构，并给出学习顺序

# 灵感发散（inspire）
从认知科学角度，给我一些关于改进 RAG 记忆系统的启发

# 知识检索（use_tool → rag_search）
知识库里 LangGraph 的 checkpoint 是怎么用的？
```

---

## API 一览

### 聊天

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 流式聊天（SSE），`use_rag` 切换 RAG |
| `POST` | `/chat/graph` | Agent 编排（SSE 事件：meta / plan / sources / content） |

### 会话

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/sessions` | 会话列表 |
| `POST` | `/sessions` | 新建会话 |
| `PUT` | `/sessions/{id}/rename` | 重命名 |
| `DELETE` | `/sessions/{id}` | 删除 |
| `GET` | `/sessions/{id}/messages` | 历史消息 |

### 知识库

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/documents/upload` | 上传文档（MinIO → 解析 → 分块 → 向量化 → Milvus + PG） |
| `GET` | `/api/documents` | 文档列表 |
| `DELETE` | `/api/documents/{object_key:path}` | 删除（BM25 索引 → 持久层 → PG 三处清理） |

### 可观测

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | PG / Milvus / MinIO / LLM / Embedding 五项依赖健康状态 + 各自延迟 |
| `GET` | `/api/metrics` | trace 聚合（最近 20 次运行）+ planning 专项指标 |
| `GET` | `/monitor` | 监控仪表盘 HTML |

---

## 项目结构

```
personal_assistant/
├── app.py                      # FastAPI 入口（聊天 / RAG / Agent / 可观测），801 行
├── db.py                       # PostgreSQL 抽象层：sessions / messages / documents
├── docker-compose.yml          # 4 容器基础设施
├── pyproject.toml
│
├── agent/                      # LangGraph Agent
│   ├── main_graph.py           # 主图构建 + tool_execute 循环 + trace 封装（514 行，待拆分）
│   ├── state.py                # MainState + StateField 枚举
│   ├── router.py               # LLM 五分类意图路由 + JSON 容错
│   ├── bound.py                # deny-first 安检：DANGER_ZONES / NEVER_DO / IRON_LAWS
│   ├── context_budget.py       # memory / history / tool 三区字符预算
│   ├── llm_setting.py          # LLM 单例 + tenacity 重试 + 超时 + 降级（阶段 8.0a，尚未接入主图）
│   ├── trace.py                # JSONL 结构化追踪 + LangSmith 钩子
│   ├── metrics.py              # trace 聚合 + planning 指标
│   ├── health.py               # 五项依赖健康检查
│   ├── task_*.py               # Plan-and-Execute 四节点
│   ├── inspire_*.py            # 灵感引擎发散 / 收敛
│   ├── nodes/                  # load_context / result_synthesis / memory_update
│   └── tools/                  # registry（含 BOUND 分类）/ rag_search / web_search
│
├── rag/                        # RAG 知识库
│   ├── config.py               # 全部配置项与默认值（环境变量以此为准）
│   ├── indexer.py              # 文档摄入 + MD5 去重 + 增量索引
│   ├── rag_service.py          # 检索 + 生成编排（含空结果诚实降级）
│   ├── evaluate.py             # RAGAS 评估 + 中文报告，712 行
│   ├── embedding.py            # BGE 本地 / API 双模式
│   ├── parser/                 # 策略模式 4 种解析器：pdf / docx / markdown / text
│   ├── chunker/                # semantic_splitter + parent_child_builder
│   ├── storage/                # minio_client + vector_store（Milvus 父子双集合）
│   └── retrieval/              # bm25 + vector_retriever + rrf_fusion
│
├── static/
│   ├── index.html              # 聊天前端，2,072 行
│   └── monitor.html            # 监控仪表盘，325 行
│
├── scripts/
│   ├── seed_knowledge_base.py  # 批量灌库 CLI（--dry-run / --include-discussion）
│   └── snapshot.py             # app.py 里程碑快照
│
├── test/                       # mock 测试 + 黄金路径回归
├── docs/                       # 各阶段技术方案 + 动态状态文件
├── dev_log/                    # 64 篇开发日志
├── eval_results/               # RAGAS 评估报告
├── logs/agent_trace.jsonl      # 本地 trace 日志
└── memory/MEMORY.md            # 文件式用户记忆
```

---

## 实测数据

**RAGAS 评估**（`eval_results/eval_report_20260705_131252.json`，4 条自动生成样本，重排关闭）：

| 指标 | 得分 |
|------|------|
| 忠实度 faithfulness | 0.81 |
| 上下文召回 context_recall | 0.50 |
| 上下文精确 context_precision | 0.37 |
| 答案相关度 answer_relevancy | 0.34 |

这是**基线不是结论**：样本只有 4 条，且 DeepSeek 只支持 `n=1`，`answer_relevancy` 不得不调低 strictness。列出来是为了说明「评估管线已经跑通、有可对比的基准」，而不是宣称检索质量已经达标。

**Agent trace**（`logs/agent_trace.jsonl`，35 次运行 / 145 条事件）：`run_start` 34 · `route_decision` 33 · `tool_execute` 13 · `bound_check` 13 · `plan_created` 4 · `plan_step_execute` 9 · `inspire_diverge` 1。

**黄金路径回归**（`test/agent_paths_test.py`）：5 条用例 — 闲聊 / 知识库检索 / 实时新闻 / 记忆写入 / 记忆读取。第 5 条标记为 `known_issue`（路由器把「记忆读取」误判成 `rag_search`），不计入失败；未配 `TAVILY_API_KEY` 时第 3 条自动 skip。

---

## 开发进度

```
✅ 阶段 5    RAG 全链路（父子分块 + 混合检索 + RAGAS 评估）
✅ 阶段 5.5  SQLite → PostgreSQL 迁移
✅ 阶段 6    Agent 骨架 → 文件式记忆 → Harness(BOUND/trace/黄金路径) → 多轮 loop → 灵感引擎
✅ 阶段 7.0  知识库灌入 + E2E 四用例跑通
✅ 阶段 7.1  Plan-and-Execute 任务规划
✅ 阶段 7.2  上下文工程（三区预算 + LLM 摘要）
✅ 阶段 7.3  可观测 + RAGAS 评估
✅ 阶段 7.4  展示层（前端 Agent 元数据 + README）
🔄 阶段 8    生产化 —— 见下
```

**阶段 8（进行中）**：目标是把「能跑的 demo」变成「敢让别人用的系统」，核心交付是带人工确认（HITL）的智能灌库 Agent。

| 项 | 状态 |
|----|------|
| `agent/llm_setting.py`：LLM 单例 + tenacity 指数退避重试 + 30s 超时 + `invoke_llm_safe` 降级 | ✅ 已写完，**尚未接入主图**（`main_graph.py` 仍用自己的 `get_llm` 和 9 个签名适配包装） |
| PostgresSaver 替换 MemorySaver、DB 连接池、`llm_usage` 成本表与每日熔断 | ⬜ 未开始 |
| structlog 结构化日志（`request_id` / `job_id` 双关联 ID）+ Langfuse 链路追踪 | ⬜ 未开始 |
| 智能灌库 Agent：`intake → analyze → propose → ⏸HITL → apply → commit → verify` | ⬜ 未开始（阶段 8 核心，估 4 周） |
| OSS 异地备份 + `rebuild_index.py` 一键重建 + 真实恢复演练 | ⬜ 未开始 |

详细路线见 [`docs/阶段8技术方案.md`](docs/阶段8技术方案.md)，逐项核实状态见 [`docs/阶段8准备工作清单.md`](docs/阶段8准备工作清单.md)。

---

## 已知限制

写在这里是因为面试官会对照代码看，与其被发现不如自己先说清楚。

| 限制 | 影响 | 归属 |
|------|------|------|
| Agent Graph 非真流式：`result_synthesis` 用 `model.invoke()`，跑完一次性推送 | 长回答要等全部生成完才出字 | 阶段 8.2 astream 重构 |
| checkpoint 用 `MemorySaver`，存在进程内存里 | 服务重启，会话存档全丢 | 阶段 8.0a |
| 前端收到 SSE `error` 事件不展示错误，仍显示「思考中」 | 出错时用户看不到发生了什么 | 阶段 8.2 |
| 黄金路径 case 5「记忆读取」被路由误判为 `rag_search` | 意图路由准确度，已用 golden set 记录在案 | 阶段 8.2 |
| BM25 检索 `limit` 参数有 bug；`bound.py` 对 `target` 直接 `fnmatch`，路径未规范化 | 检索召回与安检边界 | 阶段 8.0b |
| 端口 1000 硬编码在 `app.py`；没有 `.env.example`；`tenacity` 已在用但漏写进 `pyproject.toml` | 别人 clone 下来跑不顺 | 阶段 8.0b |
| `/api/health`、`/api/metrics` 返回裸 JSON | 给人看应该走 `/monitor` | 阶段 8.5 |
| `document_search` 工具是注册表占位（`func: None`） | 路由若选中它会执行失败 | 待清理 |
| 代码假设单 worker 进程（BM25 索引、LLM 单例、MemorySaver 都在进程内） | 不能直接多 worker 横向扩容 | 待文档化 |

---

## 测试

```bash
# 上下文工程 mock（三区预算 + 消息裁剪）
uv run python test/agent_context_test.py

# Plan-and-Execute mock（规划 → 执行 → 重规划 → 汇总）
uv run python test/agent_plan_test.py

# 黄金路径回归（真实调 LLM，需 .env）
uv run python test/agent_paths_test.py
```

---

## 相关资源

- [DeepSeek API](https://platform.deepseek.com/api-docs/) · [LangGraph](https://langchain-ai.github.io/langgraph/) · [Milvus](https://milvus.io/docs/) · [RAGAS](https://docs.ragas.io/) · [BGE Embedding](https://huggingface.co/BAAI/bge-large-zh-v1.5)
- RRF 原论文：Cormack et al., *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009

---

**作者**：[Yukang317](https://github.com/Yukang317)
**最后更新**：2026-09-15
