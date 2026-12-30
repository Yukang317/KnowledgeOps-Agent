"""
个人 AI 助理 — FastAPI 主服务入口（app.py）

阶段 6.2：RAG + Agent Graph + 文件记忆
启动：uv run app.py
历史快照：backups/snapshots/（由 scripts/snapshot.py 管理）
"""

import uuid
import datetime
import json          # SSE 事件格式用 json.dumps()
import asyncio       # 流式生成器中的 await asyncio.sleep()
from typing import Any, Literal

import os
import db  # 数据库抽象层（PostgreSQL），替代原来的 sqlite3
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse  # StreamingResponse 用于 SSE 流式输出
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
import uvicorn

# RAG 模块导入
from rag.config import Config
from rag.indexer import DocumentIndexer
from rag.rag_service import RagService
from rag.embedding import EmbeddingService
from rag.retrieval.vector_retriever import VectorRetriever
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.rrf_fusion import RRFFusion
from rag.storage.vector_store import MilvusVectorStore
from fastapi import HTTPException, UploadFile, File, Form  # 文件上传
from fastapi.concurrency import run_in_threadpool        # 把同步重活丢线程池，避免阻塞事件循环

# Agent Graph运行入口——P1 的核心：/chat/graph 调这个函数，不再直调 DeepSeek
from agent.main_graph import run_graph, run_graph_debug
from agent.state import StateField
from agent.tools.base import ToolResult
# 阶段 8.0a：LLM 成本记账表。导入 ensure_table 并改名，启动时和 db.init_db() 一起建表
# 此刻效果：执行后 PG 里会有 llm_usage 表和 idx_llm_usage_created_at 索引
from agent.llm_usage import ensure_table as ensure_llm_usage_table
# 阶段 8.1 #19：成本面板数据源——budget_status 返回今日/本月花费与预算状态，
# usage_summary 返回最近 N 天按天汇总；/api/usage 把它们包成一个 JSON 给 /monitor
from agent.llm_usage import budget_status, usage_summary

# 阶段 7.3：健康检查 + Trace 指标（供 /api/health、/api/metrics、/monitor 使用）
from agent.health import get_health_status
from agent.metrics import get_metrics_summary
# 阶段 8.0b：结构化日志三件套（都在项目根目录 logging_setup.py）
#   setup_logging  启动时配置：控制台彩色 + logs/app.log JSON 按天轮转
#   bind_request_id 每个请求生成/沿用 8 位 request_id，之后日志自动带它
#   clear_context   每个请求结束时清空上下文，防止 request_id 漏到下一个请求
from logging_setup import setup_logging, bind_request_id, clear_context

# 阶段 8.1：灌库智能体任务表 + 子图节点
from agent import task_store
from agent.task_store import ensure_agent_tasks_table
from agent.subgraphs.ingest import nodes as ingest_nodes
# 切片 2：confirm 接口校验人工编辑提案用的白名单与 Pydantic 模型
from agent.subgraphs.ingest.state import EDITABLE_PROPOSAL_FIELDS, Proposal

import threading


# ── 环境变量 & OpenAI 客户端 ─────────────────────────────────────────────

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL")
model = "deepseek-chat"
client = OpenAI(api_key=api_key, base_url=base_url)

# ── FastAPI 应用 & 中间件 ────────────────────────────────────────────────

app = FastAPI(title="个人助理 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# 阶段 8.0b：每个 HTTP 请求先经过这个中间件（FastAPI 的 @app.middleware("http") 表示拦截所有 HTTP 请求）
@app.middleware("http")
async def add_request_id_middleware(request, call_next):
    # 请求头里带了 X-Request-ID 就沿用（此刻值例："gw-7d1a2b"），没带（.get 返回 None）就自动生成 8 位
    # 生成/沿用后绑进 contextvars：这个请求处理期间的所有日志自动带上 request_id
    rid = bind_request_id(request.headers.get("X-Request-ID"))
    try:
        # call_next(request)：把请求交给真正的路由处理函数（比如 /chat/graph），返回响应对象
        response = await call_next(request)
    finally:
        # 无论路由正常返回还是抛异常，finally 都执行 → 清掉上下文，防止 request_id 漏到下一个请求
        clear_context()
    # 把同一个 ID 写进响应头返回给前端（此刻值例：响应头 X-Request-ID: gw-7d1a2b）
    # 用户报障时截图里能看到这个 ID，直接去 logs/app.log 里 grep 就能定位这次请求的日志
    response.headers["X-Request-ID"] = rid
    return response

# 托管静态文件（JS/CSS 等，避免 CDN 被墙问题）
app.mount("/static", StaticFiles(directory="static"), name="static")

# ── 数据模型 ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    question: str
    stream: bool = False    # 是否启用流式输出（默认关闭，保持向后兼容）
    use_rag: bool = False   # 是否使用知识库检索


class ChatResponse(BaseModel):
    created_at: str
    reply: str

class SessionInfo(BaseModel):
    session_id: str         # 会话 ID
    title: str             # 会话标题
    message_count: int     # 消息数量
    updated_at: str        # 最新一条消息的时间

class MessageInfo(BaseModel):
    role: str           # system / user / assistant
    content: str        # 消息内容
    created_at: str     # 创建时间

class DocumentInfo(BaseModel):
    """文档列表项的响应模型"""
    id: int
    filename: str
    file_type: str
    file_size: int
    object_key: str
    file_md5: str
    parent_count: int
    child_count: int
    created_at: str

class RagChatResponse(BaseModel):
    """RAG 模式下的聊天响应模型（比普通 ChatResponse 多了 sources）"""
    created_at: str
    reply: str
    sources: list[dict] = []    # 参考文档列表
    token_usage: dict = {}      # LLM 的 token 使用情况
    latency_ms: int = 0         # 检索 + 生成的总延迟

class GraphChatRequest(BaseModel):
    """Agent Graph 聊天请求体。

    和 ChatRequest 的区别：
    - 没有 use_rag：RAG 由 Agent 的 intent_route 自动决定是否调 rag_search 工具
    - stream 默认 False：P1 先跑通 JSON；stream=True 走下面的 SSE 生成器
    """
    session_id: str
    question: str
    stream: bool = False

class GraphChatResponse(BaseModel):
    """Agent Graph 非流式响应——字段和 ChatResponse 保持一致，前端好复用。"""
    created_at: str
    reply: str

class IngestConfirmRequest(BaseModel):
    """8.1 灌库任务人工确认请求体；切片 2 HITL#1 支持 proposal_patch 编辑提案。"""
    # 语法：Literal 限定枚举；此刻 confirm 请求体的 decision 只能是 "ok" 或 "discard"，其他值 422
    decision: Literal["ok", "discard"]
    # 切片 2：HITL#1 请求 ok 时可带编辑补丁（白名单字段）；用 Any 让非对象也能统一返回 400
    proposal_patch: Any = None



# —— 数据库操作（全部委托给 db.py，底层 PostgreSQL）


async def generate_stream_response(session_id: str, messages: list[dict], model_name: str):
    """
    流式调用 DeepSeek，逐块产出 SSE 事件字符串。

    工作流程：
      1. 调用 OpenAI API（stream=True），获得一个流式迭代器
      2. 遍历每个 chunk，提取 delta.content（增量文本）
      3. 累加完整回复内容（流结束后写入数据库）
      4. 每收到一个 chunk 就 yield 一条 SSE 事件给前端
      5. 流结束后：把完整回复写入 PostgreSQL，再 yield 结束信号

    SSE 事件格式：data: {"content":"...", "finished":false, "created_at":"..."}\n\n

    Args:
        session_id: 当前会话 ID，用于写入数据库
        messages: 完整的消息历史（含 system prompt + 用户问题）
        model_name: 模型名称（"deepseek-chat"）

    Yields:
        str: 格式为 "data: {json}\n\n" 的 SSE 事件字符串
    """
    try:
        # ── 调用 DeepSeek 流式 API ──
        # stream=True 让 OpenAI SDK 返回一个迭代器，而不是等完整响应
        stream = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.7,
            stream=True,
        )

        # ── 逐块读取并转发给前端 ──
        accumulated = ""            # 累积完整回复文本，用于最终写入数据库
        for chunk in stream:
            # 检查当前 chunk 是否包含有效的文本内容
            # 有些 chunk 是空的（如流开始的元数据），需要跳过
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                accumulated += content

                # 构建 SSE 事件数据
                event = {
                    "content": content,           # 本次增量文本（可能只有1-2个字）
                    "finished": False,            # 尚未结束
                    "created_at": datetime.datetime.now().isoformat(),
                }
                # SSE 协议格式：data: {json}\n\n
                # ensure_ascii=False 保留中文原文不转义
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

                # 让出控制权，避免阻塞事件循环（好习惯，虽然单用户影响不大）
                await asyncio.sleep(0.01)

        # ── 流结束：保存完整回复到数据库 ──
        if accumulated:
            db.save_message(session_id, "assistant", accumulated)

        # ── 发送结束信号：通知前端流已完成 ──
        final = {
            "content": "",                       # 结束事件无内容
            "finished": True,                    # 标记流结束
            "created_at": datetime.datetime.now().isoformat(),
        }
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"

    except Exception as e:
        # ── 错误处理：通知前端流已中断 ──
        error_event = {
            "error": str(e),                     # 错误信息
            "finished": True,                    # 标记流结束（异常终止）
            "created_at": datetime.datetime.now().isoformat(),
        }
        yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"


async def generate_rag_stream_response(session_id: str, question: str):
    """
    RAG 流式查询的 SSE 生成器。

    和 generate_stream_response 的区别：
      - 检索在 LLM 之前完成，先推送 sources 事件（引用了哪些文档）
      - LLM 调用走 RagService.query_stream() 而非直接调 DeepSeek
      - SSE 格式增加 type 字段：sources / delta / complete / error

    Args:
        session_id: 当前会话 ID，用于最终写入数据库
        question: 用户问题（已保存到 DB，这里只用于检索 + 生成）

    Yields:
        str: SSE 事件字符串
    """
    try:
        rag_service = get_rag_service()
        accumulated = ""

        # query_stream 返回 AsyncGenerator，每次 yield 一个 dict：
        #   {"type": "sources",  "documents": [...]}     → 参考文档列表
        #   {"type": "delta",    "content": "你好"}       → LLM 逐 token
        #   {"type": "complete", "token_usage": {...}}    → 结束信号
        #   {"type": "error",    "content": "..."}        → 异常
        async for event in rag_service.query_stream(question):
            event_type = event.get("type")

            if event_type == "sources":
                sse = {
                    "type": "sources",
                    "sources": event.get("documents", []),
                    "finished": False,
                }
                yield f"data: {json.dumps(sse, ensure_ascii=False)}\n\n"

            elif event_type == "delta":
                content = event.get("content", "")
                accumulated += content
                sse = {
                    "type": "delta",
                    "content": content,
                    "finished": False,
                }
                yield f"data: {json.dumps(sse, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.01)

            elif event_type == "complete":
                if accumulated:
                    db.save_message(session_id, "assistant", accumulated)
                sse = {
                    "type": "complete",
                    "content": "",
                    "finished": True,
                    "token_usage": event.get("token_usage", {}),
                }
                yield f"data: {json.dumps(sse, ensure_ascii=False)}\n\n"

            elif event_type == "error":
                raise Exception(event.get("content", "RAG 查询未知错误"))

    except Exception as e:
        # 把底层技术异常映射为用户能看懂的中文提示
        error_msg = str(e)
        if "Milvus" in error_msg or "Connection" in error_msg:
            user_error = "知识库服务暂不可用，请稍后重试。如果问题继续，请检查 Milvus 服务是否正常运行。"
        elif "索引尚未构建" in error_msg:
            user_error = "知识库中暂无文档，请先上传文档后再开启知识库提问。"
        else:
            user_error = f"知识库查询出错：{error_msg}"

        error_event = {
            "error": user_error,
            "finished": True,
        }
        yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        

def _extract_graph_metadata(final_state: dict) -> dict:
    """从 Graph 最终 State 提取前端展示用的元数据（意图、规划步骤、RAG 引用）。"""
    intent = final_state.get(StateField.INTENT, "") or "unknown"
    plan = final_state.get(StateField.PLAN, []) or []
    step_results = final_state.get(StateField.STEP_RESULTS, []) or []
    plan_stop_reason = final_state.get(StateField.PLAN_STOP_REASON, "")

    steps_display: list[dict] = []
    for i, step in enumerate(plan):
        status = "pending"
        if i < len(step_results):
            sr = step_results[i]
            if isinstance(sr, dict):
                status = "done" if sr.get("success") else "failed"
            else:
                status = "done" if getattr(sr, "success", False) else "failed"
        steps_display.append({
            "step_id": step.get("step_id", i + 1),
            "description": step.get("description", ""),
            "tool": step.get("tool"),
            "status": status,
        })

    sources: list[dict] = []
    seen_keys: set[str] = set()
    for tr in final_state.get(StateField.TOOL_RESULTS, []) or []:
        if isinstance(tr, ToolResult):
            artifacts = tr.artifacts or {}
        elif isinstance(tr, dict):
            artifacts = tr.get("artifacts") or {}
        else:
            continue
        for src in artifacts.get("sources", []):
            if not isinstance(src, dict):
                continue
            key = src.get("child_id") or src.get("doc_path_name") or ""
            if key and key in seen_keys:
                continue
            if key:
                seen_keys.add(key)
            sources.append(src)

    return {
        "intent": intent,
        "plan": steps_display,
        "plan_stop_reason": plan_stop_reason,
        "sources": sources,
    }


async def generate_graph_stream_response(session_id: str, question: str):
    """Agent Graph 的 SSE 生成器（P1 简化版：Graph 跑完后一次性推送元数据 + 全文）。

    为什么不是真流式？
    - Agent Graph 的 result_synthesis 用的是 model.invoke()（同步、非 stream）
    - P1 目标是先跑通「前端 → Graph → MEMORY.md」链路，真流式留 P1.5

    数据流：
      前端 POST /chat/graph {stream:true}
        → 本函数 run_in_executor 调 run_graph_debug()
          → load_context → intent_route → [task|inspire|general_chat|use_tool]
          → result_synthesis / task_aggregate → memory_update
        → SSE 推 meta / plan / sources → {content: 全文} → {finished:true}

    注意：result_synthesis 已经 save_message 了，这里不要再写 PG。
    """
    try:
        loop = asyncio.get_event_loop()
        future = loop.run_in_executor(None, run_graph_debug, session_id, question)
        final_state = await future

        reply = final_state.get(StateField.FINAL_RESPONSE, "")
        meta = _extract_graph_metadata(final_state)

        meta_event = {
            "type": "meta",
            "intent": meta["intent"],
            "plan_stop_reason": meta["plan_stop_reason"],
        }
        yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"

        if meta["plan"]:
            plan_event = {
                "type": "plan",
                "steps": meta["plan"],
                "plan_stop_reason": meta["plan_stop_reason"],
            }
            yield f"data: {json.dumps(plan_event, ensure_ascii=False)}\n\n"

        if meta["sources"]:
            sources_event = {
                "type": "sources",
                "sources": meta["sources"],
            }
            yield f"data: {json.dumps(sources_event, ensure_ascii=False)}\n\n"

        event = {
            "content": reply,
            "finished": False,
            "created_at": datetime.datetime.now().isoformat(),
        }
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        final = {
            "content": "",
            "finished": True,
            "created_at": datetime.datetime.now().isoformat(),
        }
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"

    except Exception as e:
        error_event = {
            "error": f"Agent Graph 处理出错：{e}",
            "finished": True,
            "created_at": datetime.datetime.now().isoformat(),
        }
        yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        


# —— RAG 服务懒加载 ———————————————————————————————————————————————————————

_rag_service: RagService | None = None      # 知识检索：接收查询、混合检索、重排、LLM生成。加载BM25索引、BGE、重排模型等
_indexer: DocumentIndexer | None = None     # 文档摄入：解析、分块、向量化、存入；rag离线。连接Milvus、MinIO、加载嵌入模型
_rag_lock = threading.Lock()                # 只给初始化用的锁
_indexer_lock = threading.Lock()            # 索引器初始化锁（并发上传时只初始化一份）

def get_rag_service() -> RagService:
    """懒加载 Ragservice（首次调用时从Milvus 构建 BM25 + 加载 BGE 模型"""
    global _rag_service
    if _rag_service is not None:    # 第一次检查：已有实例 → 什么都不做，直接返回
        return _rag_service
    
    with _rag_lock:                 # 没有实例 → 排队、检查、初始化 -> 抢锁，只让一个线程进去初始化
        if _rag_service is None:    # 第二次检查：等锁时可能别人造好了，再确认一次
            print("[RAG] 正在初始化 RAG 服务...")
            vs = MilvusVectorStore()        # 向量存储实例：将文档向量数据存入Milvus
            emb = EmbeddingService()        # 嵌入服务实例

            # 从 Milvus 读全量 child_chunks 构建 BM25。
            # - 所有文档的文本内容都已经存在 Milvus 里了（在 MILVUS_CHILD_COLLECTION 这个集合中）
            # - BM25 需要什么？需要所有文档的文本。既然文本已经在 Milvus 里了，那就直接从 Milvus 读出来，不用再单独存一份。
            bm25 = BM25Index(language="zh")
            try:
                # 从Milvus的子块集合中查出所有chunk（文本内容）
                # 用 query_all 分批拉全量：固定 limit=2000 会把超过 2000 的子块静默截断
                all_chunks = vs.query_all(
                    collection_name=Config.MILVUS_CHILD_COLLECTION,
                    filter_expr=f'embedding_model == "{Config.get_embedding_model_name()}"',
                    output_fields=["child_id", "content", "doc_path_name"],
                )
                # all_chunks = [
                #     {"child_id": "chunk_001", "content": "DeepSeek API 是一个..."},
                #     {"child_id": "chunk_002", "content": "向量检索的原理是..."},
                #     # ... 最多 2000 条
                # ]

                # 建立关键词索引，搜“关键词”得到包含“关键词”的chunk
                if all_chunks:
                    bm25.build_index(
                        [c["content"] for c in all_chunks],
                        [c["doc_path_name"] for c in all_chunks],
                    )
                    print(f"[RAG] BM25 索引已从 Milvus 构建完成，包含 {len(all_chunks)} 个文档")
                else:
                    print("[RAG] Milvus 中暂无数据，无法构建 BM25 索引")

            except Exception as e:
                print(f"[RAG] 从 Milvus 构建 BM25 索引时出错：{e}")

            retriever = VectorRetriever(emb, vs)
            rrf = RRFFusion(k=60)
            _rag_service = RagService(
                bm25_index=bm25,             # 有状态索引，建立好后保存在内存中
                vector_retriever=retriever,  # 无状态索引，milvus已经存好内容了，只需要搜索
                rrf_fusion=rrf,
            )
            print("[RAG] RAG 服务初始化完成")

    return _rag_service

# 上传文档时调用
def get_indexer() -> DocumentIndexer:
    """懒加载 Indexer（双检锁，防止并发上传时重复初始化多份连接/模型）"""
    global _indexer
    if _indexer is not None:
        return _indexer
    with _indexer_lock:
        if _indexer is None:
            _indexer = DocumentIndexer()    # 内部初始化了parser、embedder、vector_store、minio
            print("[RAG] 索引器初始化完成")
    return _indexer

def update_bm25_after_uploads(chunks_text: list[str], doc_ids: list[str]) -> None:
    """文档上传后增量更新 BM25 索引"""
    if _rag_service is None:
        return print("[RAG] RAG 服务未初始化，无法更新 BM25 索引")
    # 如果有上传新文档，全量重建BM250kapi模型
    if chunks_text:
        _rag_service.bm25_index.add_chunks(
            chunks_text,
            doc_ids,
        )




# ── API 端点 ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    """GET /：返回聊天前端页面"""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

# 健康检查
@app.get("/api/health")
def api_health():
    """GET /api/health：检查 PG / Milvus / MinIO / LLM / Embedding / 检查点存储 六项依赖。
    
    返回示例：
      {"status": "ok", "generated_at": "...", "checks": {...}}
    status 为 degraded 表示至少一项失败，HTTP 仍 200（方便监控页展示详情）。
    """
    return get_health_status()

# 指标聚合
@app.get("/api/metrics")
def api_metrics():
    """GET /api/metrics：从 logs/agent_trace.jsonl 聚合运行指标。

    返回 overview（总次数、错误率、意图分布、最近运行）
    """
    return get_metrics_summary()


@app.get("/api/usage")
def api_usage(days: int = 7):
    """GET /api/usage：LLM 成本预算状态 + 最近 N 天按天用量，供 /monitor 成本面板使用。

    Args:
        days: 往前统计多少天，默认 7；这里夹到 1–30，防止传入 0/负数/超大值。

    Returns:
        dict: budget_status() 的字段 + "daily" 按天汇总列表。
        此刻值示例（days=7，今天花费 0.12 元、本月 3.4 元）：
          {
            "today_cost": 0.12, "daily_budget": 2.0, "daily_exceeded": False,
            "month_cost": 3.4, "monthly_budget": 60.0, "monthly_exceeded": False,
            "daily": [{"day": "2026-12-30", "calls": 5, "tokens": 8000, "cost": 0.12}]
          }
    """
    # 夹范围：days 来自查询字符串，可能是 0 或 9999；
    # 顺序先 max 下限 1，再 min 上限 30，保证 1 <= days <= 30（此刻值例：7 → 7）
    days = min(max(int(days), 1), 30)
    # **budget_status() 把预算状态字典展开到顶层，再并上 daily 明细
    return {
        **budget_status(),
        "daily": usage_summary(days),
    }

# 监控仪表盘
@app.get("/monitor", response_class=HTMLResponse)
def monitor_page():
    """GET /monitor：返回监控仪表盘页面（static/monitor.html）。"""
    with open("static/monitor.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/chat")
async def chat(req: ChatRequest):
    """
    POST /chat：接收问题 → 加载历史 → 调 LLM → 保存结果 → 返回

    四种模式（由 stream + use_rag 组合控制）：
      - stream=false, use_rag=false：直调 DeepSeek → JSON
      - stream=true,  use_rag=false：直调 DeepSeek → SSE 流式
      - stream=false, use_rag=true ：RAG 检索 → DeepSeek → JSON（含 sources）
      - stream=true,  use_rag=true ：RAG 检索 → DeepSeek → SSE 流式（含 sources）
    """

    # ── 加载历史 & 首次自动补 system prompt ──
    messages = db.load_messages(req.session_id)
    if not messages:
        messages.append({
            "role": "system",
            "content": "你是一个乐于助人的个人助理，用中文回答所有问题。",
        })
        db.save_message(req.session_id, "system", messages[0]["content"])

    # ── 用户消息：写入内存 + 写入数据库 ──
    messages.append({"role": "user", "content": req.question})
    db.save_message(req.session_id, "user", req.question)

    # ═══════════════════════════════════════════════════════════
    # 🆕 RAG 分支：use_rag=True 时走检索增强生成
    # ═══════════════════════════════════════════════════════════
    if req.use_rag:
        if req.stream:
            # RAG 流式：SSE（先推 sources，再逐块推文本）
            return StreamingResponse(
                generate_rag_stream_response(req.session_id, req.question),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        else:
            # RAG 非流式：检索 → 重排 → LLM 生成 → 返回 JSON
            rag_service = get_rag_service()
            result = rag_service.query(req.question)

            # 助手回复写入数据库
            db.save_message(req.session_id, "assistant", result["answer"])

            return RagChatResponse(
                created_at=datetime.datetime.now().isoformat(),
                reply=result["answer"],
                sources=result.get("sources", []),
                token_usage=result.get("token_usage", {}),
                latency_ms=result.get("latency_ms", 0),
            )

    # ═══════════════════════════════════════════════════════════
    # 普通聊天分支（use_rag=False，完全保持原有逻辑）
    # ═══════════════════════════════════════════════════════════
    if req.stream:
        # ========== 流式路径：SSE ==========
        return StreamingResponse(
            generate_stream_response(req.session_id, messages, model),
            media_type="text/event-stream",       # SSE 的标准 MIME 类型
            headers={
                "Cache-Control": "no-cache",      # 禁止浏览器/代理缓存 SSE 流
                "Connection": "keep-alive",       # 保持 TCP 连接不关闭
            },
        )
    else:
        # ========== 非流式路径：JSON ==========
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
        )
        reply_content = response.choices[0].message.content

        # 助手回复：写入内存 + 写入数据库
        messages.append({"role": "assistant", "content": reply_content})
        db.save_message(req.session_id, "assistant", reply_content)

        return ChatResponse(
            created_at=datetime.datetime.now().isoformat(),
            reply=reply_content,
        )


@app.post("/chat/graph")
async def chat_graph(req: GraphChatRequest):
    """
    POST /chat/graph：走 LangGraph Agent 全链路（含记忆更新）。
    
    和 /chat 的分工：
    - /chat        → 直调 DeepSeek 或 RagService（旧路径，RAG toggle 仍用它）
    - /chat/graph  → Agent Graph（意图路由 + 工具 + 记忆）
    
    消息持久化：由 agent/nodes/result_synthesis.py 负责，本端点不再 save_message。
    """
    # 做判断是为了一个函数端点支持两种响应模式
    if req.stream:
        return StreamingResponse(
            generate_graph_stream_response(req.session_id, req.question),   # 生成器函数
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",       # 禁止浏览器/代理缓存 SSE 流
                "Connection": "keep-alive",         # 保持 TCP 连接不关闭
            },
        )

    # 非流式：直接调 run_graph，返回 JSON
    reply = run_graph(req.session_id, req.question)
    return GraphChatResponse(
        created_at=datetime.datetime.now().isoformat(),
        reply=reply,
    )

@app.post("/sessions")
def create_session():
    """POST /sessions：创建新会话，返回session_id"""
    new_id = uuid.uuid4().hex  # 32位随机字符串
    db.create_session(new_id)  # 显式创建 sessions 记录
    return {"session_id": new_id}

@app.get("/sessions")
def get_sessions():
    """GET /sessions：列出所有会话（侧边栏用）"""
    return db.list_sessions()  # 返回一个list，fastapi会自动转为json

# 路径参数 {session_id} 会自动从 URL 里提取值传给函数参数，这是 FastAPI 的内置特性。
@app.delete("/sessions/{session_id}")
def remove_session(session_id: str):
    """DELETE /sessions/{session_id}：删除指定会话"""
    db.delete_session(session_id)
    return {"ok": True}

@app.put("/sessions/{session_id}/rename")
def rename_session(session_id: str, payload: dict):
    """PUT /sessions/{session_id}/rename：重命名会话"""
    title = payload.get("title", "").strip()
    if not title:
        return {"ok": False, "error": "标题不能为空"}
    ok = db.rename_session(session_id, title)
    return {"ok": ok}

@app.get("/sessions/{session_id}/messages")
def get_messages(session_id: str):
    """GET /sessions/{session_id}/messages：获取指定会话的所有消息"""
    messages_list = db.load_messages_with_time(session_id)
    return messages_list


def _increment_bm25_for_document(object_key: str, file_md5: str, is_update: bool = False) -> None:
    """把刚上传文档的子块加入内存 BM25 索引（同步函数，由线程池调用）。

    当同名文档被更新时：
      1. 内存 BM25 还留着旧版本的 chunk，必须先按 object_key 移除；
      2. Milvus 的 delete 是最终一致（延迟可见），刚删掉的旧行短时间内仍可能被查到，
         所以查询时必须带上 doc_md5 == 本次文件 md5，只取新版本的行。
    """
    if _rag_service is None:
        return
    vs = _rag_service.vector_retriever.vector_store
    child_chunks = vs.query_all(
        collection_name=Config.MILVUS_CHILD_COLLECTION,
        filter_expr=(
            f"doc_path_name == {json.dumps(object_key)} "
            f"and doc_md5 == {json.dumps(file_md5)}"
        ),
        output_fields=["child_id", "content"],
    )
    if child_chunks:
        if is_update:
            # BM25 的 doc_id 存的是 object_key，直接按它移除旧版本全部 chunk
            _rag_service.bm25_index.remove_by_doc_ids([object_key])
        # 每个 chunk 的 doc_id 都是这篇文档的 object_key
        update_bm25_after_uploads(
            [c["content"] for c in child_chunks],
            [object_key] * len(child_chunks),
        )


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    POST /api/documents/upload：上传文档，完成 解析→分块→向量化→MinIO+Milvus 双存储

    请求格式：multipart/form-data，字段名 file
    响应：DocumentInfo（含 object_key、file_md5、父子块数量等）
    """
    # 1. 读取上传文件的全部字节，并校验空文件 / 大小上限
    file_data = await file.read()
    if not file_data:
        raise HTTPException(status_code=400, detail="上传的文件是空的")
    if len(file_data) > Config.MAX_FILE_SIZE:
        limit_mb = Config.MAX_FILE_SIZE // 1024 // 1024
        raise HTTPException(status_code=413, detail=f"文件太大，最大支持 {limit_mb} MB")

    # 2. 调用索引器：解析 → 分块 → 向量化 → MinIO + Milvus 双写
    #    这是同步重活（解析 + embedding 网络调用 + 写库），必须丢线程池执行，
    #    否则会卡住事件循环，让正在进行的聊天 SSE 全部停住
    indexer = await run_in_threadpool(get_indexer)
    try:
        result = await run_in_threadpool(indexer.index_document, file_data, file.filename)
    except ValueError as e:
        # 不支持的文件类型 / 解析后内容为空 → 返回 400 让前端展示具体原因
        raise HTTPException(status_code=400, detail=str(e))

    # 跳过已存在的文件（内容相同的文件不做重复处理）
    if result["status"] == "skipped":
        return result

    # 3. 保存/更新文档元数据到 PostgreSQL（同名文件更新时走 UPSERT）
    doc_id = await run_in_threadpool(
        db.save_document,
        file.filename,
        result["file_type"],
        len(file_data),
        result["object_key"],
        result["file_md5"],
        result["parent_count"],
        result["child_count"],
    )

    # 4. 如果 RAG 服务已初始化，增量更新 BM25 索引（重建分词同样丢线程池）
    if _rag_service is not None:
        try:
            await run_in_threadpool(
                _increment_bm25_for_document,
                result["object_key"],
                result["file_md5"],
                result["status"] == "updated",
            )
        except Exception as e:
            print(f"[RAG] 上传后 BM25 更新失败（不影响上传本身）: {e}")

    # 5. 返回文档信息（含数据库自增 ID）
    return {
        "id": doc_id,
        "filename": file.filename,
        "file_type": result["file_type"],
        "file_size": len(file_data),
        "object_key": result["object_key"],
        "file_md5": result["file_md5"],
        "parent_count": result["parent_count"],
        "child_count": result["child_count"],
        "status": result["status"],
    }

@app.get("/api/documents")
def get_documents():
    """
    GET /api/documents: 列出所有已上传的文档，按创建时间倒序

    返回：List[DocumentInfo]
    """
    return db.list_documents()

@app.delete("/api/documents/{object_key:path}")
async def delete_document(object_key: str):
    """
    DELETE /api/documents/{object_key}：删除指定文档（三存储清理）

    :path 转换器让 object_key 里的 / 不被 FastAPI 当成路由分隔符截断。
    删除涉及 Milvus/MinIO 同步调用和 BM25 全量重建，丢线程池执行避免阻塞事件循环。
    """
    return await run_in_threadpool(_delete_document_sync, object_key)


def _delete_document_sync(object_key: str) -> dict:
    """删除文档的三存储清理（同步逻辑）。

    删除顺序（重要！）：① BM25 先移除 → ② MinIO+Milvus 删 → ③ PG 删
    为什么 BM25 要在 Milvus 删除之前？因为 remove_by_doc_ids 不依赖 Milvus，
    但如果先删 Milvus 再删 BM25，中间出错了 BM25 里还留着脏数据。
    """
    # ① 如果 RAG 服务已初始化，先从 BM25 内存索引中移除该文档
    #    复用 _rag_service 内部的 vector_store，不重复 new
    if _rag_service is not None:
        try:
            removed = _rag_service.bm25_index.remove_by_doc_ids([object_key])
            print(f"[RAG] BM25 已移除 {removed} 个 chunk（文档: {object_key}）")
        except Exception as e:
            print(f"[RAG] BM25 移除失败（不影响删除本身）: {e}")

    # ② 从 MinIO + Milvus 删向量和原始文件
    indexer = get_indexer()
    delete_result = indexer.delete_document(object_key)

    # ③ 从 PostgreSQL 删除元数据
    db_deleted = db.delete_document_by_key(object_key)

    return {
        "ok": True,
        "object_key": object_key,
        "parent_deleted": delete_result["parent_deleted"],
        "child_deleted": delete_result["child_deleted"],
        "db_deleted": db_deleted,
    }


# ── 阶段 8.1：灌库任务 API（三个任务接口 + SSE 进度 + ingest 页面）────────────

_ingest_threads_lock = threading.Lock()     # 保护下面 set 的锁，避免两个请求线程同时改它
_ingest_active_tasks: set[str] = set()      # 只记录当前进程正在跑的任务 ID


def _start_ingest_thread(task_id: str, resume_value=None) -> bool:
    """在后台线程运行/恢复灌库子图；同一任务已有线程在跑时返回 False。"""
    with _ingest_threads_lock:          # 进入时加锁，离开代码块自动解锁
        if task_id in _ingest_active_tasks:     # 同一个 task_id 已有线程在跑就拒绝（同一个任务第二次请求）
            return False
        _ingest_active_tasks.add(task_id)       # 把当前 task_id 记成“运行中”

    # 闭包：外层函数的局部变量 task_id、resume_value 会被内层 _worker 记住
    # threading.Thread(target=_worker) 要的正是一个“没有参数、启动时调用”的函数
    # 每个 _start_ingest_thread 调用都会创建自己的 _worker 和它捕获的那次 task_id，不会互相混。
    def _worker() -> None:
        try:
            # 真正执行图
            ingest_nodes.run_ingest_graph(task_id, resume_value=resume_value)
        except Exception:
            # run_ingest_graph 内部已把失败写回任务；这里只防止线程异常泄漏
            pass
        # 不管成功失败都执行：从运行中集合移除，否则任务完成后会永远被当成“运行中”，以后再也无法确认；也    允许以后再操作这个任务
        finally:
            with _ingest_threads_lock:
                _ingest_active_tasks.discard(task_id)

    threading.Thread(
        target=_worker,             # 注意：传的是函数对象本身，没有加括号；线程启动后才调用它
        name=f"ingest-{task_id[:8]}",
        daemon=True                 # 守护线程：主进程退出时这个线程跟着结束
    ).start()  # 不同 task_id 可以同时跑
    return True


@app.post("/api/ingest/tasks")
async def create_ingest_task(file: UploadFile = File(...)):
    """创建灌库任务：校验文件 → 原文落 MinIO → 建 agent_tasks → 后台跑子图。"""
    file_data = await file.read()          # 异步读上传文件的全部字节
    if not file_data:
        raise HTTPException(status_code=400, detail="上传的文件是空的")
    if len(file_data) > Config.MAX_FILE_SIZE:
        # 在这里先挡一次大文件，返回 413；prepare_upload 里还会再校验一次
        limit_mb = Config.MAX_FILE_SIZE // 1024 // 1024
        raise HTTPException(status_code=413, detail=f"文件太大，最大支持 {limit_mb} MB")

    try:
        # prepare_upload 是同步的（MinIO + PG），放线程池避免阻塞事件循环
        task = await run_in_threadpool(ingest_nodes.prepare_upload, file_data, file.filename)
    except ValueError as e:
        # prepare_upload 校验失败（空/超限/不支持后缀）→ 400
        raise HTTPException(status_code=400, detail=str(e))

    # 起后台 daemon 线程跑图；此时任务行已经建好（status=pending）
    _start_ingest_thread(task["task_id"])
    return task


@app.get("/api/ingest/tasks")
def list_ingest_tasks():
    """GET /api/ingest/tasks：返回最近任务列表（给页面任务列表用）。"""
    return task_store.list_tasks()


@app.get("/api/ingest/tasks/{task_id}")
def get_ingest_task(task_id: str):
    """GET /api/ingest/tasks/{task_id}：按任务 id 查单个任务；不存在 404。"""
    task = task_store.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task


@app.post("/api/ingest/tasks/{task_id}/confirm")
def confirm_ingest_task(task_id: str, req: IngestConfirmRequest):
    """提交某次 HITL 的人工决定；切片 2：HITL#1 可带 proposal_patch 编辑提案。

    非法编辑（非对象 / 非白名单字段 / 非法重叠或 child_size > parent_size /
    非 HITL#1 / discard 携带 patch）统一 400，且不改任务状态与提案。
    """
    task = task_store.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    # 只有当前正在等确认的任务才能 confirm，防止乱序提交（其他状态 409）
    if task["status"] not in (
        task_store.STATUS_WAITING_CONFIRM_1,
        task_store.STATUS_WAITING_CONFIRM_2,
    ):
        raise HTTPException(
            status_code=409,
            detail=f"当前状态 {task['status']} 不在等待确认中",
        )

    resume_value: dict[str, Any] = {"decision": req.decision}
    if req.proposal_patch is not None:
        patch = req.proposal_patch
        # 仅允许 waiting_confirm_1 且 decision=ok 时携带 patch
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="proposal_patch 必须是 JSON 对象")
        if task["status"] != task_store.STATUS_WAITING_CONFIRM_1:
            raise HTTPException(status_code=400, detail="只有 HITL#1 允许编辑提案")
        if req.decision != "ok":
            raise HTTPException(status_code=400, detail="discard 时不能携带 proposal_patch")
        
        # 白名单校验：confidence/reason 及其他未知键都不可编辑
        unknown = sorted(key for key in patch if key not in EDITABLE_PROPOSAL_FIELDS)
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"proposal_patch 包含不可编辑字段: {', '.join(unknown)}",
            )
        payload = task.get("payload") or {}
        current = payload.get("proposal")
        if not isinstance(current, dict):
            raise HTTPException(status_code=400, detail="当前任务没有可编辑的提案")
        try:
            # 当前提案 || patch 后走和模型提案同一套 Proposal 校验（含 child_size <= parent_size）
            Proposal.model_validate({**current, **patch})
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=f"提案校验失败: {exc}")
        resume_value["proposal_patch"] = patch

    # 恢复图：传 resume_value；同一 task 已有线程在跑则返回 False → 409
    # 启动一个后台线程，返回 200 给前端页面，此时图还没完成
    if not _start_ingest_thread(task_id, resume_value=resume_value):
        raise HTTPException(status_code=409, detail="任务正在处理中，请稍候")
    return {"ok": True, "task_id": task_id, "decision": req.decision}


async def _ingest_events_stream(task_id: str):
    """轮询任务行，把状态/进度/提案变化推给 ingest.html（SSE）。"""
    last_progress_len = -1     # 初始 -1，保证第一次轮询一定推送
    last_status = None
    while True:
        # 同步查 PG 放到线程池，避免阻塞 asyncio 事件循环
        task = await run_in_threadpool(task_store.get_task, task_id)
        if task is None:
            yield f"data: {json.dumps({'type': 'error', 'error': '任务不存在'}, ensure_ascii=False)}\n\n"
            return

        payload = task.get("payload") or {}
        progress = payload.get("progress") or []
        # != 或长度变化就推一条；此刻 last_progress_len 初始 -1，所以第一次一定推
        if task["status"] != last_status or len(progress) != last_progress_len:
            last_status = task["status"]
            last_progress_len = len(progress)
            event = {
                "type": "task",
                "task_id": task_id,
                "filename": task.get("filename"),
                "status": task["status"],              # 当前任务状态，如 waiting_confirm_1
                "current_node": task.get("current_node"),  # 当前节点名
                "progress": progress,                  # 时间线列表（payload.progress）
                "proposal": payload.get("proposal"),   # HITL#1 展示用
                "proposal_original": payload.get("proposal_original"),          # 切片 2：模型原始提案
                "proposal_edited_fields": payload.get("proposal_edited_fields"),# 切片 2：实际改动字段
                "staging": payload.get("staging"),     # HITL#2 展示用
                "dedup": payload.get("dedup"),         # 切片 2：去重/同名判断结果
                "commit_result": payload.get("commit_result"),
                "verify_result": payload.get("verify_result"),
                "error": task.get("error"),
            }
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        # 终态：任务已结束，关闭 SSE 流（不再轮询）
        if task["status"] in (
            task_store.STATUS_SUCCEEDED,
            task_store.STATUS_FAILED,
            task_store.STATUS_DISCARDED,
            task_store.STATUS_SKIPPED,
        ):
            return
        await asyncio.sleep(0.5)   # 每 0.5 秒轮询一次 PG


@app.get("/api/ingest/tasks/{task_id}/events")
async def ingest_task_events(task_id: str):
    """GET /api/ingest/tasks/{task_id}/events：返回该任务的 SSE 流。"""
    return StreamingResponse(
        _ingest_events_stream(task_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/ingest", response_class=HTMLResponse)
def ingest_page():
    """GET /ingest：返回灌库任务页面（static/ingest.html）。"""
    with open("static/ingest.html", "r", encoding="utf-8") as f:
        return f.read()







# ── 启动入口 ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 阶段 8.0b：先配日志（之后所有日志走 logs/app.log JSON + 控制台；只调一次）
    # 此刻效果：挂上文件 handler（TimedRotatingFileHandler）+ 控制台 handler 到 root logger
    setup_logging()
    db.init_db()  # 建业务表 sessions / messages / documents（已存在则跳过）
    # 阶段 8.0a：llm_usage 表单独建（建表失败直接抛出，启动时就暴露 PG 问题）
    # 此刻效果：PG 里出现 llm_usage 表 + created_at 索引
    ensure_llm_usage_table()
    # 阶段 8.1：agent_tasks 任务表（灌库任务状态/提案/进度）
    ensure_agent_tasks_table()
    print("[启动] 数据库已初始化（messages + documents + llm_usage + agent_tasks）")
    print("[启动] RAG 服务采用懒加载，首次 RAG 请求时初始化（连接 Milvus + 加载 BGE + 构建 BM25）")
    # 阶段 8.1 #19：端口从环境变量读（原来写死 1000）；没配就沿用 1000
    # 此刻值例：.env 未配 APP_PORT → app_port=1000；APP_HOST 未配 → app_host="0.0.0.0"
    app_host = os.getenv("APP_HOST", "0.0.0.0")
    app_port = int(os.getenv("APP_PORT", "1000"))
    # 启动 Web 服务；单 worker（日志轮转的「单 worker 假设」）就在这行保证，多 worker 需改日志方案
    print(f"[启动] Web 服务监听 {app_host}:{app_port}（单 worker）")
    uvicorn.run(app, host=app_host, port=app_port)
