# 个人 AI 助理（Personal Assistant）

> 基于 LangGraph 从零构建的个人 AI Agent：具备**任务规划（Plan-and-Execute）**、RAG 知识检索、灵感发散、文件式记忆能力；实现 deny-first 安全约束层、本地 + LangSmith 双层可观测、RAGAS 评估体系；Docker 四容器部署。

一个运行在阿里云 ECS 上的个人 AI 助理系统。既是日常知识管理与学习规划的生产力工具，也是 LLM 应用开发全链路（FastAPI → RAG → Agent → 评估 → 可观测）的完整练手项目。

**在线入口**：聊天页 `/` · 监控页 `/monitor` · 健康检查 `/api/health`

---

## 核心能力

| 能力 | 说明 |
|------|------|
| **Plan-and-Execute 任务规划** | LLM 生成多步计划 → 逐步执行工具 → 重规划 → 汇总交付 |
| **RAG 知识库** | 文档上传 → 语义分块 → 混合检索（BM25 + 向量 RRF）→ 可选重排 → 引用溯源 |
| **灵感引擎** | 发散查询 → 并行搜索 → 证据门收敛 → 跨界思路合成 |
| **文件式记忆** | `MEMORY.md` 持久画像，LLM 定期摘要（非粗暴截断） |
| **上下文工程** | 记忆 / 历史 / 工具结果三区 token 预算，长会话 LLM 压缩 |
| **Deny-first 安检** | 工具调用前 BOUND 约束层，LLM 可犯错但系统不让错误落地 |
| **双层可观测** | 本地 `agent_trace.jsonl` + LangSmith（可选）+ `/monitor` 仪表盘 |
| **RAGAS 评估** | 忠实度 / 上下文召回 / 精确度 / 答案相关度，中文报告输出 |

---

## 架构总览

```mermaid
flowchart TB
    subgraph Client["浏览器"]
        UI["static/index.html<br/>聊天 + 知识库 + 模式徽章"]
        MON["static/monitor.html<br/>trace / planning 指标"]
    end

    subgraph FastAPI["FastAPI :8000"]
        CHAT["/chat<br/>直调 LLM / RAG"]
        GRAPH["/chat/graph<br/>Agent 编排"]
        RAGAPI["/api/documents/*"]
        OBS["/api/health · /api/metrics"]
    end

    subgraph Agent["LangGraph Agent"]
        LC["load_context<br/>PG 历史 + MEMORY.md + 预算"]
        IR["intent_route<br/>general · tool · inspire · task"]
        TE["tool_execute<br/>BOUND 安检 + while-true"]
        TP["task_planner → step_executor ⇄ replan → aggregate"]
        INS["inspire_diverge → inspire_converge"]
        RS["result_synthesis"]
        MU["memory_update<br/>LLM 摘要写盘"]
    end

    subgraph RAG["RAG 检索管线"]
        BM25["BM25 关键词"]
        VEC["Milvus 向量"]
        RRF["RRF 融合 → 重排"]
        LLM["DeepSeek 生成"]
    end

    subgraph Storage["三存储系统"]
        PG[("PostgreSQL :15433<br/>元数据 + 聊天")]
        MV[("Milvus :19530<br/>父子块向量")]
        MN[("MinIO :9000<br/>原始文件")]
    end

    UI --> CHAT & GRAPH & RAGAPI
    MON --> OBS
    GRAPH --> LC --> IR
    IR -->|general_chat| RS
    IR -->|use_tool| TE --> RS
    IR -->|inspire| INS --> MU
    IR -->|task| TP --> MU
    RS --> MU
    TE --> RAG
    CHAT --> RAG
    RAG --> BM25 & VEC --> RRF --> LLM
    RAGAPI --> MN & MV & PG
    RAG --> MV
    LC --> PG
    MU --> PG
```

### Agent 主图（当前）

```
START
  → load_context（PG 历史 + MEMORY.md + 三区预算）
  → intent_route（LLM 五类意图）
      ├─ general_chat → result_synthesis → memory_update → END
      ├─ use_tool     → tool_execute（BOUND 安检）→ result_synthesis → memory_update → END
      ├─ inspire      → inspire_diverge → inspire_converge → memory_update → END
      └─ task         → task_planner → task_step_executor ⇄ task_replan → task_aggregate → memory_update → END
```

### 三存储协作

| 存储 | 端口 | 职责 | 关联键 |
|------|------|------|--------|
| **MinIO** | 9000 | 原始文档（PDF / Word / MD / TXT） | `object_key` |
| **Milvus** | 19530 | 向量索引 + chunk 文本（父子双集合） | `child_id` / `parent_id` |
| **PostgreSQL** | 15433 | 文档元数据、聊天记录、会话管理 | `doc_id` / `session_id` |

---

## 关键设计决策

### 为什么用 Plan-and-Execute，而不是 ReAct 单轮工具？

复杂任务（「帮我整理 RAG 架构要点并给出学习路径」）需要**先规划、再逐步执行、失败可重规划**。ReAct 适合单次事实查询；Plan-and-Execute 把「规划」和「执行」解耦，前端可展示步骤进度，trace 可统计 planning 成功率与平均步数。

### 为什么用 BGE-large-zh + 混合检索？

中文场景下 BGE-large-zh-v1.5（1024 维）在语义检索上表现稳定。纯向量检索对专有名词、版本号不敏感；BM25 补关键词召回，RRF 融合两者优势。默认 Embedding 走 SiliconFlow API（ECS 内存友好），本地模式可选。

### 为什么 deny-first 安检（BOUND）？

工具调用不可完全信任 LLM 的输出。`check_bound()` 在每次 `tool_execute` 前做确定性检查：禁止触碰 `.env` / `data/*`、禁止删除文件、禁止任意 shell。LLM 路由错了，系统在代码层拦截。

### 为什么文件式记忆 + 三区预算？

`MEMORY.md` 可读可编辑，比纯向量记忆更适合个人助理。磁盘保留完整记忆；进 prompt 时若超 `budget.memory` 才临时 LLM 摘要。历史消息、工具结果各自有预算，避免长会话撑爆上下文。

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 后端 | FastAPI + Uvicorn · Python 3.12 · uv |
| Agent | LangGraph · LangChain · MemorySaver checkpoint |
| LLM | DeepSeek API（OpenAI 兼容） |
| 向量库 | Milvus Standalone 2.4 · IVF_FLAT · 父子双集合 |
| 对象存储 | MinIO（S3 兼容） |
| 关系库 | PostgreSQL 17 |
| Embedding | BGE-large-zh-v1.5 · 本地 / SiliconFlow API 双模式 |
| 检索 | BM25 + 向量 → RRF(k=60) → bge-reranker-large（可选） |
| 分块 | 语义分块 · 父块 2048/128 · 子块 512/64 |
| 评估 | RAGAS（Faithfulness / Context Recall / Precision / Relevancy） |
| 可观测 | 本地 JSONL trace · LangSmith（可选）· `/monitor` |
| 前端 | 单文件 HTML/CSS/JS · marked + DOMPurify |
| 部署 | Docker Compose（etcd + MinIO + Milvus + PostgreSQL） |

---

## 快速开始

### 环境要求

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) 包管理器
- Docker + Docker Compose
- DeepSeek API Key（必需）
- SiliconFlow API Key（Embedding 默认走 API，推荐）

### 1. 克隆并安装依赖

```bash
cd personal_assistant
uv sync
```

### 2. 一键启动基础设施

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

### 3. 配置环境变量

创建 `.env`（参考 `rag/config.py` 默认值）：

```bash
# LLM（必需）
DEEPSEEK_API_KEY=sk-xxx
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat

# Embedding（推荐 API 模式，ECS 省内存）
EMBEDDING_MODE=api
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5

# PostgreSQL
PG_HOST=127.0.0.1
PG_PORT=15433
PG_USER=postgres
PG_PASSWORD=postgres
PG_DATABASE=personal_assistant

# 可选：LangSmith 追踪
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=lsv2_xxx
```

### 4. 启动服务

```bash
uv run app.py
```

| 页面 | URL |
|------|-----|
| 聊天界面 | http://localhost:8000/ |
| 监控仪表盘 | http://localhost:8000/monitor |
| 健康检查 | http://localhost:8000/api/health |
| 运行指标 | http://localhost:8000/api/metrics |

### 5.（可选）灌入示例知识库

把 `dev_log/` 和 `docs/` 下的 Markdown 批量入库：

```bash
uv run python scripts/seed_knowledge_base.py
```

### 6.（可选）跑 RAGAS 评估

```bash
uv run python rag/evaluate.py
# 报告输出到 eval_results/
```

---

## 使用说明

### 聊天模式

| 开关 | 路径 | 行为 |
|------|------|------|
| 🧠 智能 **ON** + 📚 知识库 **OFF** | `/chat/graph` | Agent 编排：意图路由 → 工具 / 规划 / 灵感 |
| 📚 知识库 **ON** | `/chat` | 直调 RAG 管线，SSE 推送引用来源 |
| 两者都 **OFF** | `/chat` | 直调 DeepSeek，无记忆无检索 |

智能模式下，前端会展示：

- **模式徽章**：🎯 任务规划 · 💡 灵感发散 · 🔧 工具调用 · 💬 普通对话
- **规划步骤卡片**：task 意图的多步进度
- **引用来源卡片**：RAG 检索到的文档片段

### 示例提问

```
# 任务规划
帮我分步骤整理一下本项目的 RAG 架构，并给出学习顺序

# 灵感发散
从认知科学角度，给我一些关于改进 RAG 记忆系统的启发

# 知识检索
知识库里 LangGraph 的 checkpoint 是怎么用的？
```

---

## API 一览

### 聊天

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 流式聊天（SSE），`use_rag` 切换 RAG |
| `POST` | `/chat/graph` | Agent 编排（SSE：meta / plan / sources / content） |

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
| `POST` | `/api/documents/upload` | 上传文档 |
| `GET` | `/api/documents` | 文档列表 |
| `DELETE` | `/api/documents/{object_key:path}` | 删除（BM25 → 持久层 → PG） |

### 可观测

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 依赖健康状态 |
| `GET` | `/api/metrics` | trace 统计 + planning 指标 |
| `GET` | `/monitor` | 监控仪表盘 HTML |

---

## 项目结构

```
personal_assistant/
├── app.py                      # FastAPI 入口（聊天 / RAG / Agent / 可观测）
├── db.py                       # PostgreSQL 抽象层
├── docker-compose.yml          # 4 容器基础设施
├── pyproject.toml
│
├── agent/                      # LangGraph Agent
│   ├── main_graph.py           # 主图：5 意图分支 + task 子图
│   ├── router.py               # LLM 意图路由
│   ├── bound.py                # BOUND deny-first 安检
│   ├── context_budget.py       # 三区 token 预算
│   ├── trace.py                # JSONL 结构化追踪
│   ├── metrics.py              # trace 聚合 + planning 指标
│   ├── health.py               # 依赖健康检查
│   ├── task_*.py               # Plan-and-Execute 四节点
│   ├── inspire_*.py            # 灵感引擎发散-收敛
│   ├── nodes/                  # load_context / result_synthesis / memory_update
│   └── tools/                  # rag_search / web_search 等
│
├── rag/                        # RAG 知识库
│   ├── rag_service.py          # 检索 + 生成编排
│   ├── indexer.py              # 文档摄入
│   ├── evaluate.py             # RAGAS 评估
│   ├── parser/ · chunker/ · storage/ · retrieval/
│
├── static/
│   ├── index.html              # 聊天前端
│   └── monitor.html            # 监控仪表盘
│
├── scripts/
│   ├── seed_knowledge_base.py  # 批量灌库
│   └── snapshot.py             # app.py 里程碑快照
│
├── docs/                       # 技术方案 + 进度状态
├── dev_log/                    # 开发日志
├── eval_results/               # RAGAS 评估报告
├── logs/agent_trace.jsonl      # 本地 trace 日志
└── memory/MEMORY.md            # 文件式用户记忆
```

---

## 开发进度

```
✅ 阶段 5    RAG 全链路（混合检索 + 语义分块 + 评估）
✅ 阶段 5.5  SQLite → PostgreSQL 迁移
✅ 阶段 6    Agent 骨架 → 记忆 → Harness → 多轮 loop → 灵感引擎
✅ 阶段 7.0  知识库灌入 + E2E 跑通
✅ 阶段 7.1  Plan-and-Execute 任务规划
✅ 阶段 7.2  上下文工程（三区预算 + LLM 摘要）
✅ 阶段 7.3  可观测 + RAGAS 评估
🔄 阶段 7.4  展示层（README + 前端体验升级）
```

详细进度见 [`docs/上次会话成果.md`](docs/上次会话成果.md)。

---

## 测试

```bash
# Agent 上下文工程 mock
uv run python test/agent_context_test.py

# Plan-and-Execute mock
uv run python test/agent_plan_test.py

# 黄金路径回归
uv run python test/agent_paths_test.py
```

---

## 相关资源

- [DeepSeek API](https://platform.deepseek.com/api-docs/)
- [LangGraph](https://langchain-ai.github.io/langgraph/)
- [Milvus](https://milvus.io/docs/)
- [RAGAS](https://docs.ragas.io/)
- [BGE Embedding](https://huggingface.co/BAAI/bge-large-zh-v1.5)

---

**作者**：[Yukang317](https://github.com/Yukang317)  
**最后更新**：2026-07-05
