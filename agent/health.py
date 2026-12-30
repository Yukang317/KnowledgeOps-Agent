"""
agent/health.py — 依赖健康检查（阶段 7.3）

逐项探测 Agent / RAG 依赖的外部服务，供 GET /api/health 和监控页使用。
postgresql、milvus、minio、llm、embedding、checkpointer

数据流：
  Config(.env) 读连接参数
    → health.py 对各依赖做轻量检查（SELECT 1 / list_collections / bucket_exists 等）
      → app.py GET /api/health
        → static/monitor.html 展示绿/红状态

设计原则：
  - 每个 check_* 函数独立、不抛异常，统一返回 {"ok": bool, "latency_ms": int, "message": str}
  - 不触发 RAG 懒加载（不 new RagService / EmbeddingService 本地模型），避免 health 接口拖慢 10s+
  - 全部失败时 status="degraded"，任一失败也是 degraded（不是 503，方便监控页仍展示部分信息）
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import psycopg2 # Python PostgreSQL 2.0
from minio import Minio
from openai import OpenAI
from pymilvus import MilvusClient

from rag.config import Config

import urllib3      # Minio 没有 timeout 参数，要自己给它塞一个带超时的 http_client
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout



def _elapsed_ms(t0: float) -> int:
    """把 monotonic 起点转成毫秒耗时。"""
    return int((time.monotonic() - t0) * 1000)

def _result(ok: bool, latency_ms: int, message: str, **extra: Any) -> dict[str, Any]:
    """构造单条检查结果的标准 dict。"""
    out: dict[str, Any] = {"ok": ok, "latency_ms": latency_ms, "message": message}
    out.update(extra)
    return out


# ── 单项检查 ──────────────────────────────────────────────────

def check_postgresql() -> dict[str, Any]:
    """PostgreSQL 探活：建立连接并执行 SELECT 1。
    
    复用 db.py 同款连接参数（Config.PG_*），不 import db 避免循环依赖。
    """
    # 记录开始时间，用来算耗时
    t0 = time.monotonic()
    try:
        # 第一步：建立 TCP 连接到 PG，并完成密码认证
        conn = psycopg2.connect(
            host=Config.PG_HOST,
            port=Config.PG_PORT,
            dbname=Config.PG_DATABASE,
            user=Config.PG_USER,
            password=Config.PG_PASSWORD,
            connect_timeout=3,      # 3 秒超时，不无限等
        )
        try:
            # 第二步：创建游标（cursor），相当于数据库里的"操作手柄"
            # with 语句保证游标用完自动关闭，不怕异常
            with conn.cursor() as cur:
                # 第三步：执行最轻量的查询 — "SELECT 1"
                cur.execute("SELECT 1")
                # fetchone() 取出结果（就是数字 1）
                cur.fetchone()
        finally:
            # 关闭连接
            conn.close()
        return _result(
            True,
            _elapsed_ms(t0),
            f"{Config.PG_HOST}:{Config.PG_PORT}/{Config.PG_DATABASE}",
        )
    except Exception as e:
        # 出错 返回 ok=false
        return _result(False, _elapsed_ms(t0), str(e))

def check_milvus() -> dict[str, Any]:
    """检查 Milvus 向量数据库是否活着。
    
    做法：HTTP 连接 → 调用 list_collections() → 看能返回什么。
    不创建 Collection、不做搜索（太重量级），只验证"连得上、能响应请求"。
    
    Milvus 是存文本向量的（BGE 模型把文本转成 1024 维向量），
    语义搜索时把用户问题也转成向量，在 Milvus 里找最近的文档。
    """
    t0 = time.monotonic()
    try:
        # Milvus 的连接地址：http://host:port
        uri = f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}"
        # MilvusClient 通过 HTTP 协议连 Milvus（不是 gRPC，更简单）
        # db_name：Milvus 里的"数据库"概念，类似 PG 的 database
        client = MilvusClient(uri=uri, db_name=Config.MILVUS_DB_NAME, timeout=5)
        # list_collections() 列出所有 Collection
        # Collection ≈ 数据库里的"表"，每个 Collection 存一组向量
        # 这个操作很轻量，不涉及搜索，适合健康检查
        collections = client.list_collections()
        return _result(
            True,
            _elapsed_ms(t0), 
            # 消息里带上 URI、库名、Collection 数量，方便运维一眼看到状态
            f"{uri} db={Config.MILVUS_DB_NAME} collections={len(collections)}",
            # 把 collection 名字列表也返回，监控页可以展示有哪些集合
            collections=collections,
        )
    except Exception as e:
        return _result(False, _elapsed_ms(t0), str(e))

def check_minio() -> dict[str, Any]:
    """检查 Minio 对象存储是否活着。
    
    做法：连上 MinIO → 检查配置的 bucket（桶）是否存在。
    如果 bucket 不存在，服务还在但状态标 degraded（桶可能还没建），不算彻底失败。
    
    MinIO 在这个项目里的角色：存用户上传的原始文件（PDF 文档、图片等）。
    RAG 服务从 MinIO 取文件 → 解析文本 → 分块 → 向量化 → 存入 Milvus。
    """
    t0 = time.monotonic()

    try:
        http_client = urllib3.PoolManager(          # 管理连接池的 HTTP 客户端。同域名复用 TCP 连接，不用每次都握手
            timeout=urllib3.Timeout(connect=3.0, read=5.0),     # 给所有请求设默认超时。TCP 连接最多等 3 秒（对应 PG 的 connect_timeout=3）；read=5.0：连上后等服务器回数据最多 5 秒
            retries=False,                          # 关掉自动重试，Retry(0)
        )

        # 创建 MinIO 客户端
        # endpoint 格式通常为 "host:port"
        # secure=False 表示用 HTTP 而非 HTTPS（内网环境不需要加密）
        client = Minio(
            endpoint=Config.MINIO_ENDPOINT,
            access_key=Config.MINIO_ACCESS_KEY,     # MinIO 的用户名
            secret_key=Config.MINIO_SECRET_KEY,     # MinIO 的密码
            secure=Config.MINIO_SECURE,             # 是否 HTTPS
            http_client=http_client,
        )
        # bucket_exists：检查指定的 bucket（桶）是否存在
        # bucket 类似"文件夹"或"命名空间"，所有文件都存在某个 bucket 里
        exists = client.bucket_exists(Config.MINIO_BUCKET)
        if exists:
            # bucket 存在 → 正常
            msg = f"{Config.MINIO_ENDPOINT} bucket={Config.MINIO_BUCKET}"
        else:
            # bucket 不存在，但 MinIO 服务本身是通的（能连上、能响应）
            # 把已有 bucket 列表列出来，方便运维判断是需要新建还是配置写错了
            buckets = [b.name for b in client.list_buckets()]
            msg = f"bucket '{Config.MINIO_BUCKET}' 不存在，已有: {buckets}"
        return _result(exists, _elapsed_ms(t0), msg)
    except Exception as e:
        return _result(False, _elapsed_ms(t0), str(e))

def check_llm() -> dict[str, Any]:
    """检查大语言模型（DeepSeek）API 是否可用。
    
    做法：先检查 API Key 配没配 → 连上 API → 调 models.list() 验证。
    models.list() 是 OpenAI 兼容协议的标准接口，很轻量，不会消耗 token。
    
    DeepSeek API 兼容 OpenAI 协议，所以用同一个 SDK 就能调用——只是 base_url 指向 DeepSeek 的地址。
    """
    t0 = time.monotonic()
    # 先检查 API Key 有没有配置——没 key 就没必要往下走了
    if not Config.LLM_API_KEY:
        return _result(False, _elapsed_ms(t0), "DEEPSEEK_API_KEY 未配置")

    try:
        # 创建 OpenAI 协议的客户端，但 base_url 指向 DeepSeek 的服务器
        # api_key 只是为了通过认证，不会真的花钱
        client = OpenAI(api_key=Config.LLM_API_KEY, base_url=Config.LLM_BASE_URL, timeout=5.0, max_retries=0)   # max_retries=0：健康检查不等重试，失败就报红
        # models.list()：问 API "你支持哪些模型？"
        # 这是最轻的探测方式，不消耗 token，不会产生费用
        models = client.models.list()
        # 取返回的第一个模型名做展示，证明 API 真的响应了
        # models.data 是一个列表，每个元素是一个 model 对象
        first_id = models.data[0].id if models.data else Config.LLM_MODEL
        return _result(True, _elapsed_ms(t0), f"{Config.LLM_BASE_URL} model={first_id}")
    except Exception as e:
        # models.list 可能不被某些 API 网关支持
        # 即使探测失败，还是把已配置的模型名返回，方便运维排查
        return _result(
            False,
            _elapsed_ms(t0),
            f"API 探测失败: {e}",
            configured_model=Config.LLM_MODEL,
        )


def check_embedding() -> dict[str, Any]:
    """检查 Embedding（文本向量化）服务是否可用。
    
    支持两种模式：
      - api 模式：调远程 API（和 DeepSeek 一样走 OpenAI 兼容协议）
      - local 模式：本地运行 BGE 模型（~1.3GB），不适合在 health 里加载
    
    Embedding 服务的作用：把一段中文文本变成 1024 个浮点数（向量），
    这样两段意思相近的文字，它们的向量距离也近——语义搜索靠的就是这个。
    """
    t0 = time.monotonic()
    # EMBEDDING_MODE 决定用哪种模式，在 .env 里配置
    mode = Config.EMBEDDING_MODE

    if mode == "api":
        # === api 模式：调远程 Embedding API ===
        # 同样先检查 API Key 配没配
        if not Config.EMBEDDING_API_KEY:
            return _result(
                False,
                _elapsed_ms(t0),
                "EMBEDDING_API_KEY 未配置（api 模式）",
                mode=mode,
            )
        try:
            # 和 LLM 一样的套路：OpenAI 协议，但指向 Embedding 专用 API
            client = OpenAI(
                api_key=Config.EMBEDDING_API_KEY,
                base_url=Config.EMBEDDING_API_BASE,
                timeout=5.0,
                max_retries=0
            )
            # 真调一次 embedding：把 "health" 这个单词转成向量
            # 这能验证 API Key 有效、模型名正确、API 能正常响应
            # 输入很短（一个词），token 消耗几乎为零
            resp = client.embeddings.create(
                model=Config.EMBEDDING_API_MODEL,  # 例如 "text-embedding-3-small"
                input=["health"],                    # 要向量化的文本
            )
            # 看返回的向量有多少维——例如 1024 或 1536
            # 这也验证了返回数据的格式正确
            dim = len(resp.data[0].embedding)
            return _result(
                True,
                _elapsed_ms(t0),
                f"{Config.EMBEDDING_API_BASE} dim={dim}",
                mode=mode,
                model=Config.EMBEDDING_API_MODEL,
            )
        except Exception as e:
            return _result(False, _elapsed_ms(t0), str(e), mode=mode)
    
    # === local 模式：本地 BGE 模型 ===
    # 本地模型 ~1.3GB，加载要好几秒甚至 10 秒以上
    # 如果在 health 里加载，每次调 /api/health 都得等这么久——太慢！
    # 所以 local 模式只报告"已配置好，用的时候（首次 RAG 请求）才加载"
    return _result(
        True,
        _elapsed_ms(t0),
        f"local 模式（懒加载）model={Config.EMBEDDING_LOCAL_MODEL}",
        mode=mode,
        note="首次 RAG 请求时加载，health 不触发加载",
    )



def check_llm_budget() -> dict[str, Any]:
    """检查 LLM 成本是否超预算：日 2 元为硬上限，月 60 元为告警阈值。

    做法：调 agent.llm_usage.budget_status() 实时查 llm_usage 表，
    只要今日花费 >= 2 元或本月花费 >= 60 元，就返回 ok=False，
    让 /api/health 的 status 变成 degraded、/monitor 标红。

    Returns:
        dict: 标准 health 结果，额外带 today_cost / month_cost 两个具体数值。
        此刻成功例：
            {"ok": True, "latency_ms": 3,
             "message": "今日 0.12/2.0 元，本月 3.4/60.0 元",
             "today_cost": 0.12, "month_cost": 3.4}
        此刻超限例（本月 61.5 元）：
            {"ok": False, "latency_ms": 3,
             "message": "今日 1.20/2.0 元，本月 61.5/60.0 元（月告警阈值已超）",
             "today_cost": 1.2, "month_cost": 61.5}
    """
    t0 = time.monotonic()  # 秒表起点，用来最后算 latency_ms
    try:
        # 函数内 import：health.py 顶层不加载 db.py，避免导入健康检查时连带连库依赖；
        # 测试里 patch("agent.llm_usage.budget_status") 也能命中这里
        from agent.llm_usage import budget_status

        # 此刻值例：{"today_cost": 0.12, "daily_budget": 2.0, "daily_exceeded": False,
        #            "month_cost": 3.4, "monthly_budget": 60.0, "monthly_exceeded": False}
        status = budget_status()
        today = float(status.get("today_cost", 0) or 0)        # 此刻值例：0.12
        month = float(status.get("month_cost", 0) or 0)        # 此刻值例：3.4
        daily_budget = float(status.get("daily_budget", 0) or 0)    # 此刻值：2.0
        monthly_budget = float(status.get("monthly_budget", 0) or 0)  # 此刻值：60.0
        daily_exceeded = bool(status.get("daily_exceeded"))    # 此刻值例：False
        monthly_exceeded = bool(status.get("monthly_exceeded"))  # 此刻值例：False

        # 任一超限都算不健康：日超限意味着 LLM 调用已被熔断，月超限意味着预算告警
        ok = not (daily_exceeded or monthly_exceeded)          # 此刻值例：True

        # 拼人看的消息：把今日/本月花费和对应预算都写出来，方便一眼看出离上限多远
        msg = f"今日 {today:.2f}/{daily_budget:.2f} 元，本月 {month:.2f}/{monthly_budget:.2f} 元"
        if daily_exceeded:    # 此刻值例：False；为 True 时追加说明
            msg += "（日预算已熔断）"
        if monthly_exceeded:  # 此刻值例：False；为 True 时追加说明
            msg += "（月告警阈值已超）"

        # _result 额外透出两个金额字段，/monitor 和其他调用方可直接读具体值
        return _result(
            ok,                      # 此刻值例：True → 健康检查绿点；False → 红点，整体 degraded
            _elapsed_ms(t0),         # 此刻值例：3（毫秒）
            msg,                     # 此刻值例："今日 0.12/2.00 元，本月 3.40/60.00 元"
            today_cost=today,        # 此刻值例：0.12
            month_cost=month,        # 此刻值例：3.4
        )
    except Exception as e:
        # 兜底：查库或组装出错只返回 ok=False，不能让 /api/health 变 500
        return _result(False, _elapsed_ms(t0), str(e))


def check_checkpointer() -> dict[str, Any]:
    """检查点存储探活：把 checkpointer_health() 包装成 health.py 标准结果格式。

    返回的 dict 和 check_postgresql() 等 5 项同款（供 /api/health 的 checks 汇总）：
    Return:
      成功例：{"ok": True, "latency_ms": 2, "message": "pool=2/2",
                "pool_size": 2, "pool_available": 2}
      失败例：{"ok": False, "latency_ms": 1, "message": "connection refused",
                "pool_size": 0, "pool_available": 0}
    """
    # 语法：time.monotonic() 返回一个只增不减的秒数（浮点）
    # 此刻值：例 12345.678，用来最后算 latency_ms
    # 为什么：health 每项都要报耗时，监控页显示成「2 ms」
    t0 = time.monotonic()

    try:
        # 语法：函数内 import，只有真执行到这一行才加载 agent/checkpointer.py
        # 此刻值：拿到 agent/checkpointer.py:252 的 checkpointer_health 函数对象
        # 为什么：health.py 顶层保持轻量；测试里 patch("agent.checkpointer.checkpointer_health")
        #          也能命中这里（若放顶层 import 则 patch 不到）
        from agent.checkpointer import checkpointer_health

        # 语法：调用函数，拿到 dict
        # 此刻值：PG 正常例 {"ok": True, "pool_size": 2, "pool_available": 2, "error": None}
        #          PG 挂了例 {"ok": False, "pool_size": 0, "pool_available": 0, "error": "connection refused"}
        # 为什么：checkpointer_health() 自己已吞掉异常（agent/checkpointer.py:283-292），
        #          这里只负责把它的返回格式转成 health.py 的标准格式
        raw = checkpointer_health()

        # 语法：.get(键) 取不到返回 None；bool() 转成 True/False
        # 此刻值：raw["ok"] 是 True/False → ok 还是 True/False
        # 为什么：防止底层返回缺字段或 None，后面拼 message 时不会炸
        ok = bool(raw.get("ok"))

        # 语法：.get(键, 默认值) 取不到用 0；`or 0` 把 None 也统一成 0
        # 此刻值：成功例 2 和 2；失败例 0 和 0
        # 为什么：排查时靠这两个数看连接池是否被占满（总共几条、空闲几条）
        pool_size = int(raw.get("pool_size", 0) or 0)
        pool_available = int(raw.get("pool_available", 0) or 0)

        # 语法：f-string 拼字符串；三元表达式「A if 条件 else B」二选一
        # 此刻值：成功例 "pool=2/2"；失败例 "connection refused"（raw["error"] 的值）
        # 为什么：static/monitor.html:242 只显示 message，把池占用或错误原文拼进这一句
        msg = f"pool={pool_size}/{pool_available}" if ok else str(raw.get("error") or "unknown")

        # 语法：_result() 拼标准 dict；关键字参数会原样并进 dict
        # 此刻值：例 {"ok": True, "latency_ms": 2, "message": "pool=2/2",
        #              "pool_size": 2, "pool_available": 2}
        # 为什么：6 个 check_* 都返回同一格式，get_health_status() 才能统一汇总给监控页
        return _result(
            ok,                             # 此刻值例 True → 绿点；False → 红点
            _elapsed_ms(t0),                # 此刻值例 2（毫秒）
            msg,                            # 此刻值例 "pool=2/2"
            pool_size=pool_size,            # 此刻值例 2
            pool_available=pool_available,  # 此刻值例 2
        )

    except Exception as e:
        # 语法：except Exception 接住一切普通异常，e 是异常对象
        # 此刻值：e = RuntimeError("boom") 时 str(e) == "boom"
        # 为什么：兜底。哪怕 import 失败或 checkpointer_health 意外抛异常，
        #          也只返回 ok=False，不能让整个 /api/health 接口变成 500
        return _result(False, _elapsed_ms(t0), str(e))





# ── 统一入口（app.py 调用这个函数）──────────────────────────────────

CHECK_TIMEOUT_SEC = 8   # 整个健康检查最多等待秒数（全局 deadline）

# 检查项名 → 检查函数（函数对象，调用时再加括号）
CHECKS = {
    "postgresql": check_postgresql,
    "milvus": check_milvus,
    "minio": check_minio,
    "llm": check_llm,
    "embedding": check_embedding,
    # 阶段 8.0a 遗留（12/24 补）：检查点持久化存储（PostgresSaver 三张表）的连通性
    # 此刻值：函数对象；由 get_health_status() 丢进线程池后才真正执行
    "checkpointer": check_checkpointer,
    # 阶段 8.1 #19：LLM 成本预算（日 2 元熔断 / 月 60 元告警），超限时整体 degraded
    # 此刻值：函数对象 check_llm_budget
    "llm_budget": check_llm_budget,
}



def get_health_status() -> dict[str, Any]:
    """运行全部 6 项依赖检查，组装成健康检查总结果。
    
    在 app.py 里这样用：
        @app.get("/api/health")
        def health():
            return get_health_status()
            
    前端监控页拿到这个 JSON 后，每一项绿/红显示。

    Returns:
        {
          "status": "ok" | "degraded",
          "generated_at": "2026-07-04T10:30:00+00:00",
          "checks": {
              "postgresql": {"ok": true, "latency_ms": 3, "message": "..."},
              "milvus":    {"ok": true, "latency_ms": 5, "message": "..."},
              "minio":     {"ok": true, "latency_ms": 2, "message": "..."},
              "llm":       {"ok": true, "latency_ms": 120, "message": "..."},
              "embedding": {"ok": true, "latency_ms": 80, "message": "..."},
              "checkpointer": {"ok": true, "latency_ms": 2, "message": "pool=2/2", "pool_size": 2, "pool_available": 2},
          },
        }

    意思解读：
      - status = "ok"     → 全部 6 项都通过，系统完全健康
      - status = "degraded" → 至少一项失败，系统部分功能受限但不一定完全挂
    """
    # max_workers 跟着 CHECKS 的项数走：现在 6 项（原写死 5，加第 6 项时会排队多等）
    # 此刻值：6
    executor = ThreadPoolExecutor(max_workers=len(CHECKS))
    checks: dict[str, Any] = {}
    try:
        # executor.submit(fn)把拿到的函数 fn 交给线程池执行 → 立刻返回一个 Future（取餐号）。
        futures = {name: executor.submit(fn) for name, fn in CHECKS.items()}    # 字典的 .items() 把「键值对」一条条拿出来，每个元素是一个二元组 (key, value)：
        # 不管 5 个检查有多慢，get_health_status() 总共最多等 8 秒
        deadline = time.monotonic() + CHECK_TIMEOUT_SEC     # time.monotonic() 是秒表读数——返回当前时间的秒数（浮点数），只保证一直往前走，不会因为系统时间被改而跳回过去。eg：这一刻 100.0，0.5s后读出来 100.5
        for name, fut in futures.items():   # 遍历二元组并解包
            remaining = max(0.0, deadline - time.monotonic())   # 离 deadline 还剩几秒
            try:
                checks[name] = fut.result(timeout=remaining)     # 等这个结果，最多等 remaining 秒
            except FutureTimeout:
                checks[name] = _result(
                    False,
                    int(CHECK_TIMEOUT_SEC * 1000),
                    f"检查超时（>{CHECK_TIMEOUT_SEC}s）",
                )
            except Exception as e:
                checks[name] = _result(False, 0, f"检查失败: {e}")
    finally:
        executor.shutdown(wait=False)
    
    all_ok = all(c.get("ok") for c in checks.values())
    return {
        "status": "ok" if all_ok else "degraded",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }











    # 同时调 5 个检查函数（注意这里不是并行，是一个接一个串行执行）
    # 总耗时 ≈ 5 项耗时之和（每项几毫秒到一百多毫秒，总共 < 1 秒）
    # checks = {
    #     "postgresql": check_postgresql(),
    #     "milvus": check_milvus(),
    #     "minio": check_minio(),
    #     "llm": check_llm(),
    #     "embedding": check_embedding(),
    # }
    # # 全部成功才标 "ok"，否则标 "degraded"
    # all_ok = all(c.get("ok") for c in checks.values())
    # return {
    #     "status": "ok" if all_ok else "degraded",
    #     # datetime.now(timezone.utc) 取当前 UTC 时间，isoformat() 转成标准格式
    #     # 前端可以根据这个时间判断数据有多"新鲜"
    #     "generated_at": datetime.now(timezone.utc).isoformat(),
    #     "checks": checks,
    # }