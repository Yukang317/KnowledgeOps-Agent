# 个人 AI 助理（Personal Assistant）

> 从零手写的个人知识库 Agent：上传文档 → 混合检索（BM25 + 向量）→ 意图路由与多步任务编排 → 带引用溯源的流式回答。

**项目定位**：把散落在文件夹里的个人学习笔记（72 篇开发日志、十余份技术方案）变成可检索、可追问、可多步编排的知识库。现成聊天工具要么不给出处（不敢信），要么只能做单轮检索（回答不了「整理本项目的 RAG 架构并给出学习顺序」这类需要规划的问题）。

**我的角色**：独立完成架构设计、编码、基础设施部署（阿里云 ECS / Docker Compose）、测试与 RAGAS 评估，并持续做代码审查与缺陷修复。

**关键规模**

| 指标 | 数值 |
|------|------|
| Python 业务代码（`agent/` + `rag/`） | 10,076 行（51 个文件） |
| Web 层 / 数据层 | `app.py` 835 行 · `db.py` 365 行 |
| 前端（原生 HTML/CSS/JS 单文件） | `static/index.html` 2,105 行 · `monitor.html` 333 行 |
| 离线单元测试 / Mock 用例 | 96 条，全部通过 |
| RAGAS 评估基线 | faithfulness 0.81（4 条自动生成样本） |
| 运行记录（`logs/agent_trace.jsonl`） | 35 个 trace、145 条结构化事件 |
| 开发文档 | 72 篇开发日志 + 各阶段技术方案 + 2 份代码审查报告 |

**页面入口**：聊天页 `/` · 监控页 `/monitor` · 健康检查 `/api/health` · 运行指标 `/api/metrics`

---

## 核心亮点

- **混合检索 + 父子分块**：BM25 关键词检索与 BGE 向量语义检索并行，RRF（k=60）做文档级融合；子块（512 字）负责精准召回，命中后回溯父块（2048 字）喂给 LLM，兼顾召回精度与上下文完整度。
- **LangGraph 多分支 Agent**：意图路由五分类（`general_chat` / `use_tool` / `inspire` / `task` / `unclear`），覆盖单工具循环调用、Plan-and-Execute 任务规划（规划 → 执行 ⇄ 重规划 → 汇总）、灵感发散-收敛四种执行路径。
- **文件式长期记忆**：`memory/MEMORY.md` 四段式用户画像，对话结束自动抽取结构化补丁（JSON patch）合并写回，带近似去重、线程锁、原子写与超长 LLM 摘要。
- **确定性安全边界 BOUND**：不信任 LLM 生成的工具调用，工具执行前用纯代码做 `NEVER_DO` / `DANGER_ZONES` 检查；路径判定区分「自然语言形态匹配」与「真实路径 realpath 精确判定」。
- **可观测性**：本地 JSONL 结构化追踪（20MB 轮转）+ LangSmith 可选接入 + 运行指标聚合 + 五项依赖并发健康检查（8s 总 deadline）+ `/monitor` 仪表盘。
- **认真的缺陷治理**：逐文件代码审查产出 P0/P1 缺陷清单并逐条修复，配 mock 单测与回归测试（如父块回溯失效、BM25 全量索引被 `limit=2000` 静默截断、同名文档更新撞 UNIQUE 约束、事件循环被同步重活阻塞）。

---

## 系统架构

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
        LC["load_context<br/>PG 历史 + MEMORY.md"]
        IR["intent_route<br/>五分类 + JSON 容错"]
        TE["tool_execute<br/>BOUND 安检 + 预算循环"]
        TP["task_planner → step_executor ⇄ replan → aggregate"]
        INS["inspire_diverge → inspire_converge"]
        RS["result_synthesis"]
        MU["memory_update<br/>增量 patch + 超限摘要"]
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

    subgraph EXT["外部服务"]
        LLMAPI["DeepSeek API"]
        EMBAPI["SiliconFlow BGE-large-zh-v1.5"]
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
  → load_context（PG 全量历史 + MEMORY.md 原样注入）
  → intent_route（LLM 五分类）
      ├─ general_chat → result_synthesis → memory_update → END
      ├─ use_tool     → tool_execute（BOUND 安检 + 预算循环）→ result_synthesis → memory_update → END
      ├─ inspire      → inspire_diverge → inspire_converge → memory_update → END
      └─ task         → task_planner → task_step_executor ⇄ task_replan → task_aggregate → memory_update → END
```

`unclear` 与所有路由解析异常都 fallback 到 `general_chat`，宁可自然对话也不强行分类。

### RAG 检索管线

```mermaid
flowchart TB
    Q["用户提问"]
    BM["BM25 关键词检索<br/>jieba 分词，top_k=10"]
    VS["向量检索<br/>BGE 1024 维，Milvus IVF_FLAT + IP"]
    RRF["RRF 文档级融合<br/>score = Σ 1/(k + rank)，k=60"]
    SW{"USE_RERANK"}
    CE["bge-reranker-large 重排<br/>懒加载缓存 + 向量 top1 兜底保留"]
    TOPN["取前 RERANK_TOP_N=5"]
    EMPTY{"命中是否为空"}
    HONEST["诚实降级：跳过 LLM<br/>直接说明知识库无相关内容"]
    CTX["拼接上下文：优先父块 2048 字<br/>无父块降级用子块 512 字"]
    GEN["DeepSeek SSE 生成<br/>先推 sources 再推 delta"]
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

融合键是 `doc_id`（即 MinIO `object_key`）：BM25 用 `chunk_index`（数组位置）而向量用 `chunk_id`，两者无法直接对应，`doc_id` 是两个通道唯一共有的稳定标识。同一文档命中多个 chunk 时取最佳排名。

---

## 技术栈

| 类别 | 技术选型 |
|------|----------|
| 后端 | Python 3.12 · FastAPI · Uvicorn · 依赖管理 uv |
| Agent 编排 | LangGraph（StateGraph + 条件边）· LangChain Core · MemorySaver（待替换 PostgresSaver） |
| LLM | DeepSeek API（OpenAI 兼容协议），`temperature=0.1`，单例 + tenacity 指数退避重试 + 30s 超时 + 安全降级 |
| 向量检索 | Milvus Standalone 2.4.0 · 父子双 Collection · IVF_FLAT · 内积 IP |
| 关键词检索 | BM25（jieba 中文分词 + rank-bm25） |
| Embedding | BGE-large-zh-v1.5（1024 维）· SiliconFlow API / 本地双模式 |
| 重排 | bge-reranker-large（CrossEncoder，默认关闭） |
| 对象存储 | MinIO（S3 兼容） |
| 关系数据库 | PostgreSQL 16（psycopg2） |
| 文档解析 | PyMuPDF4LLM（PDF）· markitdown（DOCX）· 自定义 Markdown / Text 解析器 |
| 评估 | RAGAS（faithfulness / context_recall / context_precision / answer_relevancy） |
| 可观测 | 本地 JSONL Trace · 自研 metrics/health · LangSmith（可选）· 监控页 |
| 前端 | 原生 HTML/CSS/JS · marked + DOMPurify（本地托管，不依赖 CDN） |
| 部署 | Docker Compose（etcd + MinIO + Milvus + PostgreSQL） |

---

## 关键工程决策与取舍

| 决策 | 备选方案 | 为什么选它 | 代价 / 局限 |
|------|----------|------------|-------------|
| **父子分块**：父 2048/128 + 子 512/64，先按 Markdown 标题与段落语义切分 | 单一固定大小分块 | 子块做向量匹配精度高；命中后按 `parent_id` 回溯完整父块喂给 LLM，上下文不碎。固定大小分块易在句子中间切断 | 维护 `parent_chunks` / `child_chunks` 两个集合，存储与索引成本翻倍；父块缺失时只能降级用子块 |
| **RRF 融合**（k=60）而非加权求和 | `α·BM25 + (1-α)·向量` 加权 | BM25 分数 0~几十、向量内积 0~1，尺度不可比；RRF 只看排名，无量纲、免调参，k=60 取自 SIGIR 2009 原论文 | 丢失分数强度信息（「断层第一」和「勉强第一」同权）；文档级融合会抹平同一文档不同 chunk 的差异 |
| **Plan-and-Execute** 而非纯 ReAct | ReAct 单轮工具循环 | 原 `tool_execute` 只能围绕同一问题反复调同一工具，无法表达「先查知识库 → 再搜外网 → 汇总」的有序多步流程；规划与执行解耦后步骤可直接推送前端进度卡片，trace 能统计 planning 指标 | 每个 task 多一次 LLM 规划调用；计划一次性生成只能事后 `replan`；受 `max_plan_steps` 上限约束 |
| **文件式长期记忆**：LLM 只输出 JSON patch，代码负责合并去重与原子写 | 每次让 LLM 重写整个记忆文件 | patch 模式体积小、可控、易测试；代码层做精确与近似去重（归一化 + 短语子集 + 字符 Jaccard），LLM 总结仅作为超长兜底 | 依赖 LLM 抽取质量；文件写入需线程锁保护（单进程假设） |
| **读路径不裁剪历史**，预算主要用于工具结果 | 每轮对历史做小预算摘要 | 对齐 Claude Code / Codex 的做法：大窗口全量注入、低频 compact，避免每轮多一次 LLM 调用且损失上下文 | 极长会话需未来引入主动 compact；当前靠 30 条硬上限兜底 |
| **deny-first 安全边界**（`agent/bound.py`） | 只靠 System Prompt 约束 | 工具名与参数由 LLM 生成，不可信；`check_bound()` 是纯确定性代码，执行前拦截禁止动作与危险路径；`check_path()` 对真实路径做 `realpath` 精确判定 | 当前工具仅有只读/联网搜索，NEVER_DO 属防御性预留；新增写/执行类工具必须同步登记 BOUND 分类 |
| **Embedding 默认走 API** | 本地加载 BGE-large-zh-v1.5 | ECS 仅 3.5GB 内存，本地模型约 1.3GB 会与 Milvus 抢内存；SiliconFlow 提供同款 1024 维模型，`EMBEDDING_MODE` 切换零迁移成本 | 每次向量化多一跳网络往返，查询文本需出站 |
| **三存储职责分离** | 合并到单一数据库 | MinIO 存原始文件、Milvus 存向量与 chunk 文本、PG 存会话与文档台账；职责清晰且向量是可重建的派生数据 | 删除文档需三处协同清理；三存储更新暂无事务补偿（已知遗留） |

---

## 核心模块说明

### 1. RAG 知识库（`rag/`）

**摄入管线**（`rag/indexer.py` → `DocumentIndexer.index_document`）

1. 校验扩展名（`.pdf` / `.docx` / `.md` / `.txt`）与文件内容，计算 MD5 与 `object_key`（`documents/YYYY/MM/filename`，已过滤路径穿越）。
2. MD5 去重：未索引 → 正常处理；MD5 相同 → 跳过；内容更新 → 删除旧向量与旧文件后重建（标记 `updated`）。
3. 策略模式解析器：`PDFParser` / `DocxParser` / `MarkdownParser` / `TextParser`，由 `DocumentParserCoordinator` 按类型分发。
4. 语义分块（`semantic_splitter.py`）→ 父子块构建（`parent_child_builder.py`）→ 父子分别 Embedding → MinIO 上传原始文件 → Milvus 写入父子集合并 flush。

**检索服务**（`rag/rag_service.py` → `RagService`）

- `_retrieve()`：BM25 + 向量双通道检索 → RRF 融合。
- `_rerank()`：可选 bge-reranker-large 重排，模型懒加载缓存复用；强制保留向量通道 top-1 防误杀。
- `_build_context()`：优先使用父块 `parent_text`，缺失时回退子块 `text`。
- `query()` / `query_stream()`：非流式与 SSE 流式生成；检索为空时跳过 LLM 返回固定的诚实降级文案。
- 上传/删除后同步维护内存 BM25 索引；初始化时通过游标分页 `query_all()` 拉取 Milvus 全量 chunk，避免单次 query 的 `limit=2000` 静默截断。

**持久化层**（`rag/storage/`）

- `MilvusVectorStore`：父子双 Collection 建表、索引、插入、带标量过滤的检索、按 `doc_path_name` 删除、`query_iterator` 游标全量分页、MD5 台账查询。
- `MinioClient`：上传 / 下载 / 删除 / 桶初始化，异常处理保证原始错误（如 `NoSuchKey`）不被变量未定义掩盖。
- `db.py`：`sessions` / `messages` / `documents` 三张表；`save_document()` 使用 `INSERT ... ON CONFLICT (object_key) DO UPDATE ... RETURNING id` UPSERT，同名文件重新上传不会 500 且元数据保持最新。

### 2. LangGraph Agent（`agent/`）

| 模块 | 职责 |
|------|------|
| `main_graph.py` | 主图组装、条件路由、`tool_execute` 循环（最大轮数 / 时间预算 / 软 token 预算 / 依据观测决定是否继续并改写查询）、带 trace 的 invoke 封装 |
| `state.py` | `MainState` TypedDict 与 `StateField` 字段常量，覆盖上下文、路由、工具、循环、灵感、任务规划六层状态 |
| `router.py` | LLM 五分类意图路由；使用 JSON prefill 减少多余输出；解析失败统一 fallback `general_chat` |
| `task_planner.py` / `task_step_executor.py` / `task_replan.py` / `task_aggregate.py` | Plan-and-Execute 四节点：JSON 规划解析与归一化、单步工具执行、失败/步数/终止判定与重规划、结构化汇总 |
| `inspire_diverge.py` / `inspire_converge.py` | 灵感引擎：发散多条查询 → 线程并行搜索 → 证据门槛检查 → 跨界合成 |
| `nodes/load_context.py` | 读取 PG 全量历史并转 LangChain 消息；原样注入 `MEMORY.md`（读路径不调 LLM） |
| `nodes/result_synthesis.py` | 合并工具/规划结果生成最终回答并持久化消息 |
| `nodes/memory_update.py` | 记忆抽取、patch 校验、Jaccard 近似去重、原子写盘（临时文件 + `os.replace` + 线程锁）、超 `MAX_MEMORY_CHARS=8000` 触发 LLM 摘要 |
| `llm_setting.py` | LLM 单例（`get_llm`）、tenacity 指数退避重试（最多 3 次调用）、30s 超时、`invoke_llm_safe` 不抛异常降级 |
| `tools/` | `ToolContext` / `ToolResult` 统一接口；注册表包含 `rag_search`（READ_ONLY）、`exa_search`、`tavily_search`（NETWORK）及 BOUND 分类 |
| `bound.py` | 确定性安全边界：`NEVER_DO`、`DANGER_ZONES`、`IRON_LAWS`；`_zone_referenced` 做路径形态匹配避免误拦，`check_path` 做 realpath 判定 |
| `trace.py` / `metrics.py` / `health.py` | JSONL 追踪（20MB 轮转、写入 try 兜底）、trace 聚合与 planning 指标、五项依赖并发健康检查（客户端超时 + 8s deadline） |

**错误隔离设计**：路由、合成、记忆更新等节点均有异常保护，LLM 调用失败有安全降级，杜绝「回答已生成已入库却被后置节点异常连带 500」。

### 3. 前端与交互（`static/`）

- 单文件聊天前端：会话列表 / 新建 / 重命名 / 删除，知识库文档上传 / 列表 / 删除，Markdown 渲染（`marked` → `DOMPurify.sanitize` 防 XSS）。
- 三种路径：🧠 智能体开关（`/chat/graph`）、📚 知识库开关（`/chat` + `use_rag`）、两者都关（直调 DeepSeek）。
- SSE 流式处理：区分 `sources` / `meta` / `plan` / `delta` / `complete` / 普通格式事件；展示意图模式徽章、规划步骤卡片（pending / done / failed）与来源引用卡片。
- 错误展示：区分服务端 error 事件与网络中断；已收到的内容保留渲染，错误信息追加展示，按钮状态可靠恢复。
- 监控页：依赖健康状态、运行概览、意图分布、最近运行列表与 Planning 指标；所有外部文本经 HTML 转义防存储型 XSS。

### 4. 数据安全与运维脚本（`scripts/`）

- `seed_knowledge_base.py`：批量灌入 `dev_log/`、`docs/` 的 Markdown（支持 `--dry-run` 与 `--include-discussion`）。
- `snapshot.py`：里程碑快照工具，备份关键入口与清单。
- `diary.py`：读取聊天记录 jsonl，调用模型生成每日工作记录到 `docs/diary/`。
- `analyze_chat.py`：统计聊天数据分布，为上下文窗口大小提供数据依据。
- `backup.py` / `rebuild_index.py`：阶段 8.0c 骨架文件（接口与注释已定，函数体待实现）——设计思路是只备份 PG + MinIO 源数据，Milvus 向量作为派生数据通过重建脚本恢复。

---

## 工程质量与实测数据

### 离线测试（Mock / 纯逻辑，无需外部服务）

全部通过（运行方式见「测试」一节）：

| 测试文件 | 覆盖内容 | 用例数 |
|----------|----------|--------|
| `test/bound_test.py` | BOUND 动作/路径判定、误拦边界、realpath 检查、约束摘要 | 37 |
| `test/app_upload_test.py` | 上传校验、UPSERT 调用、线程池委托、BM25 增量、删除三存储顺序 | 18 |
| `test/rag_web_fixes_test.py` | RRF 父块透传、扩展名分块匹配、重排懒加载与 top1 兜底、PDF 句柄、query_stream 判空等 | 13 |
| `test/agent_context_test.py` | 上下文全额注入、预算分配、消息裁剪、工具结果预算 | 9 |
| `test/agent_inspire_test260626.py` | 灵感发散解析、并行搜索、证据门槛、收敛合成 | 8 |
| `test/agent_plan_test.py` | 规划 JSON 解析、步骤执行、重规划路由、聚合 | 7 |
| `test/agent_loop_test260625.py` | 工具循环继续/停止/改写/预算等路径 | 4 |
| **合计** | | **96** |

另有 `test/agent_paths_test.py`（5 条黄金路径，真实调 LLM），其中「记忆读取」为已记录的 `known_issue`（被路由误判为 `rag_search`）。

### RAGAS 评估基线

来源：`eval_results/eval_report_20260705_131252.json`（4 条自动生成样本，重排关闭）

| 指标 | 得分 |
|------|------|
| 忠实度 faithfulness | 0.81 |
| 上下文召回 context_recall | 0.50 |
| 上下文精确 context_precision | 0.37 |
| 答案相关度 answer_relevancy | 0.34 |

> 这是**基线不是结论**：样本仅 4 条，且 DeepSeek 不支持 `n>1`，`answer_relevancy` 调低了 strictness。列出它说明「评估管线已跑通、有可对比基准」，不代表检索质量已达标。

### Trace 运行数据

`logs/agent_trace.jsonl` 共 145 条事件、35 个 trace：`run_start` 34、`route_decision` 33、`bound_check` 13、`tool_execute` 13、`plan_created` 4、`plan_step_execute` 9、`plan_aggregate` 2、`inspire_diverge` / `inspire_converge` 各 1。

---

## 快速开始

### 环境要求

- Python 3.12+、[uv](https://github.com/astral-sh/uv)、Docker + Docker Compose
- DeepSeek API Key（必需）
- SiliconFlow API Key（Embedding 默认走 API，必需；也可改 `EMBEDDING_MODE=local` 本地加载）
- Exa / Tavily API Key（可选，不配则对应联网搜索工具不可用）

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
| MinIO API / 控制台 | `localhost:9000` / `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Milvus | `localhost:19530` | — |
| etcd | `localhost:2379` | — |

> etcd / MinIO / Milvus 使用 `network_mode: host`，端口直接落在宿主机；PostgreSQL 走 `15433:5432` 端口映射。Milvus Standalone 需要 `seccomp:unconfined`。

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，至少填入 DEEPSEEK_API_KEY 与 EMBEDDING_API_KEY
```

常用变量（完整列表见 `rag/config.py`）：

| 变量 | 默认值 / 说明 |
|------|---------------|
| `DEEPSEEK_API_KEY` | 必需，DeepSeek API Key |
| `EMBEDDING_MODE` | `api`（ECS 内存受限时的默认）或 `local` |
| `EMBEDDING_API_KEY` | api 模式下必需（SiliconFlow） |
| `EXA_API_KEY` / `TAVILY_API_KEY` | 可选，联网搜索工具 |
| `USE_RERANK` | `false`；开启会加载约 1.3GB 的 bge-reranker-large |
| `PG_HOST` / `PG_PORT` / `PG_USER` / `PG_PASSWORD` / `PG_DATABASE` | PostgreSQL 连接（默认 `127.0.0.1:15433`） |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET` | MinIO 连接 |
| `MILVUS_HOST` / `MILVUS_PORT` / `MILVUS_DB_NAME` | Milvus 连接 |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | 可选，LangSmith 追踪 |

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

> 端口 1000 目前硬编码在 `app.py` 的 `uvicorn.run(...)` 中（已知限制）。

### 5.（可选）灌入示例知识库

```bash
uv run python scripts/seed_knowledge_base.py --dry-run            # 先看会灌哪些文件
uv run python scripts/seed_knowledge_base.py                      # 真正入库
uv run python scripts/seed_knowledge_base.py --include-discussion # 额外包含 docs/讨论过程/
```

### 6.（可选）运行 RAGAS 评估

```bash
uv run python rag/evaluate.py
# 从 Milvus 取父块 → 自动出题（结果缓存到 eval_results/testset.json）
# → 跑 RagService → 中文字段报告输出到 eval_results/
```

---

## 测试

```bash
# 离线单元测试 / Mock（无需外部服务，全部应通过）
PYTHONPATH=. uv run python test/bound_test.py
PYTHONPATH=. uv run python test/rag_web_fixes_test.py
PYTHONPATH=. uv run python test/app_upload_test.py
PYTHONPATH=. uv run python test/agent_context_test.py
PYTHONPATH=. uv run python test/agent_plan_test.py
PYTHONPATH=. uv run python test/agent_loop_test260625.py
PYTHONPATH=. uv run python test/agent_inspire_test260626.py

# 黄金路径回归（真实调 LLM，需要 .env 与可用的 LLM API）
PYTHONPATH=. uv run python test/agent_paths_test.py
```

---

## API 一览

### 聊天

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 流式 / 非流式聊天；`use_rag=true` 走 RAG 管线 |
| `POST` | `/chat/graph` | Agent 编排，SSE 事件：`meta` / `plan` / `sources` / `delta` / `content` |

### 会话

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/sessions` | 会话列表（最近活动倒序，含标题与消息数） |
| `POST` | `/sessions` | 新建会话 |
| `PUT` | `/sessions/{id}/rename` | 重命名会话 |
| `DELETE` | `/sessions/{id}` | 删除会话 |
| `GET` | `/sessions/{id}/messages` | 历史消息 |

### 知识库

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/api/documents/upload` | 上传文档：校验 → 解析 → 分块 → 向量化 → MinIO + Milvus → PG UPSERT |
| `GET` | `/api/documents` | 文档列表 |
| `DELETE` | `/api/documents/{object_key:path}` | 删除文档（BM25 索引 → Milvus + MinIO → PG 三处清理） |

上传大小上限 50MB（可配 `MAX_FILE_SIZE`），空文件返回 400、超限返回 413、类型不支持或解析为空返回 400；同步重活统一丢线程池执行，避免阻塞事件循环。

### 可观测

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | PG / Milvus / MinIO / LLM / Embedding 五项健康状态与延迟 |
| `GET` | `/api/metrics` | trace 聚合（最近 20 次运行）+ planning 专项指标 |
| `GET` | `/monitor` | 监控仪表盘 HTML |

---

## 项目结构

```
personal_assistant/
├── app.py                      # FastAPI 入口：聊天 / RAG / Agent / 文档 / 可观测（835 行）
├── db.py                       # PostgreSQL 抽象层：sessions / messages / documents（365 行）
├── logging_setup.py            # 阶段 8.0b 骨架：structlog 结构化日志（待实现）
├── docker-compose.yml          # etcd + MinIO + Milvus + PostgreSQL
├── pyproject.toml / uv.lock
├── .env.example                # 环境变量模板
│
├── agent/                      # LangGraph Agent
│   ├── main_graph.py           # 主图构建 + tool_execute 循环 + trace 封装
│   ├── state.py                # MainState + StateField
│   ├── router.py               # LLM 五分类意图路由
│   ├── bound.py                # deny-first 安全边界
│   ├── context_budget.py       # 三区字符预算与裁剪工具
│   ├── llm_setting.py          # LLM 单例 + tenacity 重试 + 超时 + 降级
│   ├── llm_usage.py            # 阶段 8.0a 骨架：token 记账与预算熔断（待实现）
│   ├── checkpointer.py         # 阶段 8.0a 骨架：PostgresSaver 替换 MemorySaver（待实现）
│   ├── trace.py                # JSONL 追踪 + LangSmith 钩子
│   ├── metrics.py              # trace 聚合 + planning 指标
│   ├── health.py               # 五项依赖健康检查
│   ├── task_*.py               # Plan-and-Execute 四节点
│   ├── inspire_*.py            # 灵感引擎发散 / 收敛
│   ├── nodes/                  # load_context / result_synthesis / memory_update
│   └── tools/                  # registry / base / rag_search / web_search
│
├── rag/                        # RAG 知识库
│   ├── config.py               # 全部配置项与默认值
│   ├── indexer.py              # 文档摄入 + MD5 去重 + 更新 / 删除
│   ├── rag_service.py          # 双通道检索 → RRF → 重排 → 上下文 → LLM
│   ├── evaluate.py             # RAGAS 评估 + 中文报告
│   ├── embedding.py            # BGE 本地 / API 双模式
│   ├── parser/                 # 策略模式 4 种解析器
│   ├── chunker/                # semantic_splitter + parent_child_builder
│   ├── storage/                # minio_client + vector_store（Milvus 父子双集合）
│   └── retrieval/              # bm25 + vector_retriever + rrf_fusion
│
├── static/
│   ├── index.html              # 聊天前端（2,105 行）
│   ├── monitor.html            # 监控仪表盘（333 行）
│   └── marked.min.js / purify.min.js
│
├── scripts/
│   ├── seed_knowledge_base.py  # 批量灌库 CLI
│   ├── snapshot.py             # 里程碑快照
│   ├── diary.py                # 聊天记录 → 每日工作记录
│   ├── analyze_chat.py         # 聊天数据窗口统计
│   ├── backup.py               # 阶段 8.0c 骨架：备份到 OSS（待实现）
│   └── rebuild_index.py        # 阶段 8.0c 骨架：从 MinIO + PG 重建向量库（待实现）
│
├── test/                       # 离线 mock 测试 + 黄金路径回归
├── docs/                       # 阶段技术方案、审查报告、状态文件
├── dev_log/                    # 72 篇开发日志（按阶段归档）
├── eval_results/               # RAGAS 评估报告与测试集
├── logs/agent_trace.jsonl      # 本地 trace 日志
└── memory/MEMORY.md            # 文件式用户记忆
```

---

## 开发进度与路线图

```
✅ 阶段 5     RAG 全链路（解析 / 父子分块 / 混合检索 / RAGAS 评估）
✅ 阶段 5.5   SQLite → PostgreSQL 迁移
✅ 阶段 6     Agent 骨架 → 文件式记忆 → Harness（BOUND / trace / 黄金路径）→ 多轮 loop → 灵感引擎
✅ 阶段 7.0   知识库灌入 + 端到端四用例跑通
✅ 阶段 7.1   Plan-and-Execute 任务规划
✅ 阶段 7.2   上下文工程
✅ 阶段 7.3   可观测 + RAGAS 评估
✅ 阶段 7.4   展示层（前端 Agent 元数据 + 监控页）
✅ 阶段 7 审查 P0/P1 缺陷批量修复 + RAG/Web 层逐文件审查修复（P1×8）
🔄 阶段 8     生产化：8.0a/b/c 骨架与讲义已就绪，待进入实现
```

阶段 8 的目标是把「能跑的 demo」变成「敢让别人用的系统」，核心交付是带人工确认（HITL）的智能灌库 Agent。详细方案见 [`docs/阶段8技术方案.md`](docs/阶段8技术方案.md)。

| 项 | 状态 |
|----|------|
| `agent/llm_setting.py`：LLM 单例 + 重试 + 超时 + 降级 | ✅ 已实现并接入各节点 |
| `agent/checkpointer.py`：PostgresSaver 替换 MemorySaver、PG 连接池 | ⬜ 骨架就绪，待实现 |
| `agent/llm_usage.py`：token 记账、每日成本熔断 | ⬜ 骨架就绪，待实现 |
| `logging_setup.py`：structlog JSON + request_id / job_id | ⬜ 骨架就绪，待实现 |
| `scripts/backup.py` + `rebuild_index.py`：OSS 异地备份与索引重建 | ⬜ 骨架就绪，待实现 |
| 主图规范化：节点签名统一 `(state, config)`、移除 9 个适配闭包、`tool_execute` 迁移 | ⬜ 待开始 |
| 智能灌库 Agent：`intake → analyze → propose → ⏸HITL → apply → commit → verify` | ⬜ 未开始（阶段 8 核心） |

---

## 已知限制

> 写在这里是因为面试官可能会对照代码看：与其被发现，不如自己先说清楚。

| 限制 | 影响 | 计划 |
|------|------|------|
| Agent Graph 非真流式：`result_synthesis` 使用同步 `invoke()` | 长回答需等生成完才一次性返回 | 阶段 8.2 `astream` 重构 |
| checkpoint 使用 `MemorySaver`，且当前每次请求重建图（P0-2） | 服务重启会话存档丢失；提为模块级图时需同步处理 reducer 跨轮累积 | 阶段 8.0a |
| 单 worker 假设：BM25 索引、LLM 单例、内存 checkpoint 都在进程内 | 不能直接多 worker 横向扩展 | 已文档化，后续迁移 |
| 升级为模块级图时的 P0-2 风险 | `build_graph()` 每请求重建导致 MemorySaver 形同虚设；修好图级别后 `add`/`add_messages` reducer 会开始跨轮累积 | 与 8.0a 一并处理 |
| 三存储更新无事务补偿 | `indexer` 更新文档时先删旧数据再写新数据，中途失败会丢失旧数据 | 改为先写新后删旧或引入对账 |
| 检索召回与 RRF 排名精度 | `vector_store.search()` 先去重后条数可能少于 `top_k`；RRF rank 使用 enumerate 位置而非「文档第几个出现」 | 调整召回倍率与排名计算 |
| Office 解析临时文件固定 `.tmp` 后缀 | markitdown 依赖扩展名识别格式，DOCX 上传可能解析失败 | 解析接口携带原 `file_type` 后实测 |
| BOUND 尚未接入真实写 / 执行类工具 | 当前仅只读/联网工具，`NEVER_DO` 属防御性预留，动作检查不会命中 | 接入 shell / 文件写工具时传入真实动作与路径，并调用 `check_path()` |
| 黄金路径 case 5「记忆读取」被误判为 `rag_search` | 意图路由准确度有限 | 已用 golden set 记录，计划阶段 8.2 量化优化 |
| 端口 1000 硬编码在 `app.py` | 不方便容器化 / 改端口 | 阶段 8.0b 抽配置 |
| 最近修复（`save_document` UPSERT、`query_all` 分页）缺真实库冒烟 | 已有 mock 单测与语法检查，但开发环境 Docker daemon 未启动，尚未对真实 Milvus / PG 实测 | 启动 `docker compose up -d` 后补端到端验证 |

---

## 开发文档

- 各阶段技术方案：[`docs/阶段5技术方案.md`](docs/阶段5技术方案.md) · [`docs/阶段6技术方案.md`](docs/阶段6技术方案.md) · [`docs/阶段7技术方案.md`](docs/阶段7技术方案.md) · [`docs/阶段8技术方案.md`](docs/阶段8技术方案.md)
- 代码审查报告：[`docs/审查报告_阶段7_agent层.md`](docs/审查报告_阶段7_agent层.md) · [`docs/审查报告_阶段7_rag_web层.md`](docs/审查报告_阶段7_rag_web层.md)
- 开发日志与踩坑记录：[`dev_log/`](dev_log/)（72 篇，按阶段归档）
- 当前动态状态：[`docs/上次会话成果.md`](docs/上次会话成果.md)

---

## 相关资源

- [DeepSeek API](https://platform.deepseek.com/api-docs/) · [LangGraph](https://langchain-ai.github.io/langgraph/) · [Milvus](https://milvus.io/docs/) · [RAGAS](https://docs.ragas.io/) · [BGE Embedding](https://huggingface.co/BAAI/bge-large-zh-v1.5)
- RRF 原论文：Cormack et al., *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009

---

**作者**：[Yukang317](https://github.com/Yukang317)
**最后更新**：2026-12-20
