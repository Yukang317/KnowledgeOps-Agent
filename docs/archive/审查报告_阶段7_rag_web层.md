# 阶段 7 审查报告 — RAG 与 Web 层

**日期**：2026-12-20
**审查范围**：`app.py`（807 行）、`db.py`（354 行，被 Web 层直接依赖，顺手一并审）、`rag/` 全目录（22 个文件约 4300 行）、前端 `static/index.html`（约 2075 行）+ `static/monitor.html`（325 行）
**审查方式**：逐文件完整阅读（非 grep 抽样），对确认的问题直接修复并补回归测试
**配套测试**：`test/rag_web_fixes_test.py`（13/13）、`test/app_upload_test.py`（18/18）

> 上次会话（9/15）计划审查 RAG 与 Web 层，因子智能体连接失败未产出。本次补上。

---

## 一、总览

| 级别 | 数量 | 说明 |
|------|------|------|
| P1（真实功能 bug） | 8 | 已全部修复，有测试或代码级验证 |
| P2（安全 / 稳定性 / 设计隐患） | 6 | 4 条已顺手修，2 条记录建议 |
| 信息 / 待讨论 | 3 | 不阻塞，记录备查 |

另：本次一并修复了 3 个「待优化」小项（前端 error SSE 根因、BOUND 误拦、监控页 XSS）。

---

## 二、P1 问题（已修）

### R1　RRF 融合丢掉了 `parent_text`，父块回溯永远不生效 ✅
- **位置**：`rag/retrieval/rrf_fusion.py` `fuse()` 组装返回 dict 时
- **现象**：`vector_retriever.search()` 明明返回了 `parent_text`（父块 2048 字完整上下文），`_build_rank_map` 也保留了它，但 `fuse()` 手拼输出字典时只放了 `text / doc_name / doc_type`，没放 `parent_text`。下游 `rag_service._build_context()` 写的是 `doc.get("parent_text") or doc.get("text", "")` → 永远走 fallback，**喂给 LLM 的一直是 512 字子块，父子两级的「父块」设计形同虚设**。
- **修复**：`fuse()` 输出新增 `"parent_text": vector_info.get("parent_text") if vector_info else None`（BM25-only 命中的文档没有父块，为 `None` 属正常）。
- **验证**：`test/rag_web_fixes_test.py` 用例 1。

### R2　`split_by_type` 认不出带点扩展名 `.md`，Markdown 标题分块从未生效 ✅
- **位置**：`rag/chunker/semantic_splitter.py` `split_by_type()`
- **现象**：`indexer.index_document()` 传的是 `file_type = ".md"`（带点），函数里 `doc_type.lower()` 得 `".md"`，不在 `["md", "markdown", "pdf", "docx"]` 里 → **所有文档（包括 Markdown/PDF/DOCX）都走了纯文本 `split_text()`**，按标题层级切分、保留 headers 元数据的语义分块被短路。
- **修复**：`doc_type = doc_type.lower().lstrip(".")`。
- **验证**：用例 2 验证 `".md"` 与 `"md"` 结果一致且带 headers 元数据。

### R3　同名文件内容更新时上传接口 500，元数据不更新 ✅
- **位置**：`db.py` `save_document()` + `app.py` `POST /api/documents/upload`
- **现象**：indexer 对「同名不同内容」返回 `status="updated"` 后，`app.py` 继续调 `db.save_document()` 做纯 `INSERT`。但 `documents.object_key` 有 `UNIQUE` 约束 → 第二次上传同名文件抛出 `UniqueViolation` → **接口 500，前端报错；但 MinIO/Milvus 已经实际更新完，PG 元数据却还是旧的**（parent_count、file_size、file_md5 全过时）。
- **修复**：改为 `INSERT ... ON CONFLICT (object_key) DO UPDATE SET ... RETURNING id`（UPSERT）。注：本地 PG/Milvus 容器未启动，本次只在代码层 + mock 验证了传参，**未做真实 PG 写入测试**。
- **验证**：`test/app_upload_test.py` 用例 4（参数检查）；真实 PG 需起容器后补一次冒烟。

### R4　MinIO 下载失败时抛 `UnboundLocalError` 掩盖原始异常 ✅
- **位置**：`rag/storage/minio_client.py` `download()`
- **现象**：`try: response = self.client.get_object(...)` 里若 `get_object` 抛错（文件不存在 / 网络断开），`finally` 里执行 `response.close()` → `response` 从未定义 → 抛 `UnboundLocalError`，把「NoSuchKey / 连接失败」这种真正有用的错误信息盖掉。
- **修复**：`response = None` 移到 try 前，finally 里判 `if response is not None:`。
- **验证**：用例 4（mock `get_object` 抛 `RuntimeError("NoSuchKey")`，确认原异常透出）。

### R5　`VectorRetriever.get_stats()` 缺 `Config` 导入 → NameError ✅
- **位置**：`rag/retrieval/vector_retriever.py` 第 207 行
- **现象**：`get_stats()` 里用了 `Config.MILVUS_PARENT_COLLECTION` 等，但文件顶部没 `from rag.config import Config`。目前没有调用方（只在 `RagService.get_stats()` 里链式调用），属于休眠 bug，一调就炸。
- **修复**：补 import。
- **验证**：用例 5。

### R6　重排模型每次查询都重新加载 1.3GB ✅
- **位置**：`rag/rag_service.py` `_rerank()`
- **现象**：`model = CrossEncoder("BAAI/bge-reranker-large")` 写在函数体内，注释却写「后续调用复用」——实际每次 `_rerank` 都新建实例。`USE_RERANK=true` 时每次查询都要重新加载模型（数秒级 + 内存抖动）。
- **修复**：`RagService.__init__` 初始化 `self._reranker = None`，`_rerank` 首次用到才加载，之后复用同一实例。
- **验证**：用例 6（mock `CrossEncoder`，两次 `_rerank` 只构造 1 次）。

### R7　上传 / 删除接口在事件循环里跑同步重活，会卡住整个服务 ✅
- **位置**：`app.py` `upload_document()` / `delete_document()`
- **现象**：两个端点都是 `async def`，但内部直接调用同步的 `indexer.index_document()`（解析 + embedding 网络请求 + 写 Milvus）、`remove_by_doc_ids()`（jieba 全量重分词重建 BM25）、`indexer.delete_document()`（Milvus/MinIO 同步 IO）。**执行期间 FastAPI 事件循环被完全堵死**，正在进行的聊天 SSE、`/api/health` 全部停住，上传大文件时可达几十秒。
- **修复**：用 `fastapi.concurrency.run_in_threadpool` 把重活丢进线程池；删除逻辑抽成同步函数 `_delete_document_sync()` 整体进线程池；`get_indexer()` 懒加载补双检锁（`_indexer_lock`，和 P1-9 `get_rag_service` 同一模式，防止并发上传重复初始化）。
- **验证**：`test/app_upload_test.py` 用例 4/6（确认路由行为不变）。

### R8　**定位到「BM25 limit bug」**：全量查询写死 `limit=2000`，超过就静默截断 ✅
- **位置**：`app.py` `get_rag_service()` 里从 Milvus 拉全部子块建 BM25 的 `query(..., limit=2000)`；`rag/evaluate.py` 同款 `limit=2000`；`rag/storage/vector_store.py` `get_indexed_doc_md5s()` 写死 `limit=1000`（按父块行数算，文档一多就漏文档导致重复索引）
- **现象**：子块总数超过 2000 后，BM25 只索引到前 2000 个 chunk —— **后面的文档关键词检索永远搜不到**，且没有任何报错，是无声的功能退化。
- **修复**：`MilvusVectorStore` 新增 `query_all()`：用 pymilvus 的 `query_iterator`（主键游标分批翻页）拉全量，不受单次 query limit 限制。`get_rag_service`、`evaluate._init_rag_service`、`get_indexed_doc_md5s`、上传/删除时按文档查 chunk 全部改用 `query_all()`；过滤表达式里 `object_key` 改 `json.dumps()` 拼字符串，避免文件名含引号破坏表达式。
- **验证**：代码级 + pymilvus 3.0.0 API 源码确认（`QueryIterator.next()/close()`）；**Milvus 未启动，未做真实库查询冒烟**。

---

## 三、P2 问题（安全 / 稳定性 / 设计）

### 已顺手修
| # | 位置 | 问题 | 处理 |
|---|------|------|------|
| R9 | `app.py` `upload_document()` | `Config.MAX_FILE_SIZE` 定义了从未使用，`await file.read()` 无上限 → 超大文件直接进内存可能 OOM；空文件、不支持类型 / 解析为空抛 `ValueError` → 500 裸文本 | 空文件 400、超限 413、`ValueError` 转 400，`detail` 带可读中文原因；前端 `uploadDocument`/`deleteDocument` 解析 `detail` 展示 |
| R10 | `rag/indexer.py` `_build_object_key()` | 直接用客户端传来的 `filename` 拼 MinIO object_key，`../` 可穿越路径 | 用 `os.path.basename(filename.replace("\\", "/"))` 清洗 |
| R11 | `static/monitor.html` | 监控页用 `innerHTML` 直接拼 trace 里的 `question_preview` / `error` / `check.message` 等，用户输入的 `<img onerror=...>` 会存储到 trace 并在监控页执行（存储型 XSS） | 新增 `esc()` HTML 转义，所有动态字段全部转义 |
| R12 | `rag/rag_service.py` `query_stream()` | `chunk.choices[0]` 未判空，兼容服务发 choices 为空的 chunk 时会 `IndexError` 中断流 | 加 `if not chunk.choices: continue` |
| R13 | `rag/parser/pdf_parser.py` | `NamedTemporaryFile` 句柄未关闭就 `write_bytes`，句柄泄漏（Linux 能用、Windows 会失败） | 创建后立刻 `tmp.close()` |

### 记录不修（建议后续处理）
| # | 位置 | 问题 | 建议 |
|---|------|------|------|
| R14 | `rag/parser/docx_parser.py` | 临时文件固定后缀 `.tmp`，markitdown 按扩展名识别格式，docx/xlsx 可能识别成 zip 或纯文本 | 让 `parse` 接口带上原 `file_type`（或按魔数把 `.tmp` 改成对应后缀）后再测一遍 Office 上传 |
| R15 | `rag/storage/vector_store.py` `search()` / `rrf_fusion.py` | ① `search` 先按 `top_k` 取子块命中再按 `parent_id` 去重，10 个子块命中同一父块时最终只剩 1 条，召回数少于 `top_k`；② RRF rank 用 enumerate 的位置（含同文档重复 chunk 占位），文档 B 首次出现排第 4 就是 rank=4 而非 2 | 调大子块召回倍率（如 `top_k * 3`）；rank 改成「文档第几个出现」的递增计数 |
| R16 | `rag/indexer.py` 更新路径 | 内容更新时先 `delete_document()` 删旧数据，再解析/向量化；若后面步骤失败，旧数据已没了（无回滚） | 先解析+向量化成功后再删旧数据再写入，或接受现状但记录风险 |
| R17 | `app.py` `/chat` 非流式 RAG 分支 | `rag_service.query()` 无 try，异常直接 500 裸文本 | 和流式分支一样包装用户可读错误（前端目前基本走流式） |
| R18 | `app.py` 首次 `get_rag_service()` / 老路径 `/chat` | 首次 RAG 初始化的 BM25 构建在事件循环里同步执行；`/chat` 普通流式历史消息无任何预算限制（P1-11 只改了 Agent Graph 路径） | 初始化丢线程池；旧 `/chat` 路径已非主路径，可标记 deprecated |
| R19 | 全局 | CORS `allow_origins=["*"]` 且无鉴权 | 个人本机服务可接受；若暴露公网需加鉴权/收紧 origin |

---

## 四、信息 / 观察

- `rag/evaluate.py` 的 `ctx` 取值 `s.get("parent_text") or s.get("text", "")`：R1 修好后评估用的上下文才真正是父块，之前一直拿子块评（历史评估分数偏低可用这个解释）。
- `rag_service.query_stream()` 的 `token_usage` 仍固定为空 dict（流式响应无 usage），已知设计。
- 测试目录现状：`test/bound_test.py`、`test/rag_web_fixes_test.py`、`test/app_upload_test.py`、`test/agent_context_test.py` 为纯逻辑可随时跑；其余依赖真实 LLM/外部服务。
- **未做真实基础设施冒烟**：本机 Docker daemon 未启动，Milvus/MinIO/PG(15433) 均不可用，R3/R8 的真实库行为需下次启动 `docker compose up -d` 后补一次上传 → 更新 → 查询冒烟。

---

## 五、本次一并完成的「待优化」项

| 项 | 结论 | 改动 |
|----|------|------|
| 前端 error SSE 不展示错误 | 根因：`accumulated` 用 `let` 声明在 `try` 块内，`catch` 引用它抛 `ReferenceError`，catch 自身再崩导致按钮恢复代码(1967)执行不到 → 永远「思考中」 | `accumulated`/`isServerError` 移到 try 外；区分「服务出错：」与「网络错误：」；已收到内容保留渲染、错误以红色 `.stream-error` 追加 |
| BOUND DANGER_ZONES 误拦 + NEVER_DO 重设计 | 实为「防御性预留」现状：当前工具全只读/网络搜索，没有真实危险动作；自然语言无法零误拦地判断裸文件名 | `bound.py` 重写文档说明；DANGER_ZONES 改「路径形态」匹配（`/etc/`、`~/.ssh/`、`/root/.ssh/`、`../`、`data/xxx`、`/path/.env`），`config.env`、`data/ 目录`、`.env 是什么` 全部放行；新增 `check_path()` 给未来文件工具做 realpath 精确判定 |
| （附）BOUND 补测试 | — | 新增 `test/bound_test.py` 37 用例 |
