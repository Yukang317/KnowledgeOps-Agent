"""
LangGraph 检查点持久化 — 阶段 8.0a

架构位置：
    main_graph.py 的 build_graph() 在编译图时需要一个 checkpointer。
    以前用的是 MemorySaver，State 存在进程内存里，进程一重启，
    所有会话的中间状态全部丢失。

    本模块把它换成 PostgresSaver，State 落到 PostgreSQL，
    实现「重启后能从断点续跑」——这是阶段 8.0a 的验收项之一，
    也是 8.1 智能灌库 Agent 的硬前提（HITL 暂停可能持续几小时甚至跨天，
    期间进程完全可能重启）。

    数据流：
        .env（PG_HOST / PG_PORT / ...）
          → rag.config.Config
          → build_pg_uri() 拼出 psycopg3 连接串
          → get_pool() 创建连接池单例
          → get_checkpointer() 创建 PostgresSaver 单例
          → main_graph.build_graph() 传给 graph.compile(checkpointer=...)
          → LangGraph 每执行完一个节点，自动把 State 写进 PG 的
            checkpoints / checkpoint_blobs / checkpoint_writes 三张表
          → 下次用同一个 thread_id（= session_id）调用时从存档点恢复

⚠️ 关键坑：psycopg2 与 psycopg3 是两个不同的包
    项目现有的 db.py 用的是 psycopg2（`import psycopg2`）。
    但 langgraph-checkpoint-postgres 内部要求 psycopg（v3）+ psycopg_pool。
    这两个包可以共存，互不干扰，但**不能混用连接对象**：
    db.py 的连接不能喂给 PostgresSaver，反之亦然。
    本模块自己管一个独立的 psycopg3 连接池。

依赖安装（写代码前先装）：
    uv add langgraph-checkpoint-postgres "psycopg[binary,pool]"

测试时 monkeypatch 目标：
    patch("agent.checkpointer.get_checkpointer", return_value=MemorySaver())
    或 reset_checkpointer() 清空缓存后注入
"""

from __future__ import annotations

import logging
import threading
from typing import Any
from urllib.parse import quote_plus

from langgraph.checkpoint.base import BaseCheckpointSaver  # 所有 checkpointer 的基类（MemorySaver / PostgresSaver 都继承它）
from langgraph.checkpoint.postgres import PostgresSaver   # 把检查点存进 PostgreSQL 的实现
from psycopg_pool import ConnectionPool                   # psycopg3 的连接池（注意不是 psycopg2）

from rag.config import Config  # 读 PG_HOST / PG_PORT / PG_DATABASE / PG_USER / PG_PASSWORD

logger = logging.getLogger(__name__)  # 标准 logging 的 logger，模块级，用于打本模块自己的日志

# ── 连接池参数 ────────────────────────────────────────────────────

# 池内最少保持几条空闲连接（避免每次都现连，ECS 内存小，别开太大）
# 此刻值：1（至少留 1 条已建好的连接）
PG_POOL_MIN_SIZE: int = 1

# 池内最多几条连接。阶段 8.0a 验收要求「50 并发稳定」，
# 但 FastAPI 单 worker + PG 默认 max_connections=100，开 10 条够用
# 此刻值：10
PG_POOL_MAX_SIZE: int = 10

# 从池里拿连接的等待超时（秒）；超时说明池被占满，属于需要告警的情况
# 此刻值：30.0 秒
PG_POOL_TIMEOUT: float = 30.0

# 模块级单例缓存：进程内只建一个连接池、一个 PostgresSaver
# 此刻值初始都是 None（还没初始化）；第一次 get_pool() / get_checkpointer() 后才赋值
_pool: ConnectionPool | None = None
_checkpointer: BaseCheckpointSaver | None = None

# 两把独立的锁分别保护连接池和检查点单例：
# FastAPI 的同步接口会在线程池里并发执行，两个线程同时首次调用时
# 如果不加锁，会各自创建一个连接池 / PostgresSaver，多出来的那个没人关，
# 连接一直挂在 PG 上。分两把锁（而不是共用一把），是因为 get_checkpointer()
# 持锁期间会调用 get_pool()（要拿 _POOL_LOCK）——
# 如果共用同一把锁，线程拿着锁再等同一把锁，会造成自己等自己（死锁）。
_POOL_LOCK = threading.Lock()          # 保护 _pool 的创建（此刻值：未加锁的 Lock 对象）
_CHECKPOINTER_LOCK = threading.Lock()  # 保护 _checkpointer 的创建

# 健康检查专用超时（秒）：/health 有总超时限制，不能等满 30 秒的池超时
# 此刻值：3.0 秒
_HEALTH_CONN_TIMEOUT = 3.0


def build_pg_uri() -> str:
    """把 Config 里分散的 PG_* 配置拼成 psycopg3 要的连接串。

    psycopg3 / PostgresSaver 不接受 host=/port= 这种分散参数，
    只认 "postgresql://user:password@host:port/dbname" 这种 URI 形式。

    注意密码里可能有 @ : / 等特殊字符，必须做 URL 编码，
    否则连接串会被解析错（比如密码是 "p@ss" 会被当成 host 分隔符）。

    Returns:
        str: 形如 "postgresql://postgres:postgres@127.0.0.1:15433/personal_assistant"

    Raises:
        ValueError: 关键配置（PG_DATABASE / PG_USER）缺失时。
    """
    db_name = Config.PG_DATABASE  # 数据库名，此刻值例："personal_assistant"
    user = Config.PG_USER          # 用户名，此刻值例："postgres"

    # 启动时就校验，比等到连接时报一句看不懂的 libpq 错误好排查得多
    # 此刻值：db_name="personal_assistant"、user="postgres" → 两个都不为空，不抛异常
    if not db_name or not user:
        raise ValueError(
            "PG_DATABASE / PG_USER 未配置，请检查 personal_assistant/.env"
        )

    # quote_plus 做 URL 编码：密码里如果有 @ : / # ? 这些字符，
    # 不编码的话连接串会被解析错。比如密码 "p@ss" 会让解析器
    # 把 "p" 当用户名、"ss" 当主机名
    # 此刻值例：user="postgres" → user_q="postgres"
    user_q = quote_plus(user)
    # 密码取不到时 os.getenv 返回 None，quote_plus(None) 会抛 TypeError；
    # 空密码是本地开发合法配置，用 or "" 统一成空字符串
    # 此刻值例：PG_PASSWORD="p@ss" → pwd_q="p%40ss"
    pwd_q = quote_plus(Config.PG_PASSWORD or "")

    # PG_PORT 在 Config 里本来就是字符串（os.getenv 没转 int），拼 f-string 刚好
    # 此刻值例："postgresql://postgres:postgres@127.0.0.1:15433/personal_assistant"
    return (
        f"postgresql://{user_q}:{pwd_q}@"
        f"{Config.PG_HOST}:{Config.PG_PORT}/{db_name}"
    )


def get_pool() -> ConnectionPool:
    """懒加载 psycopg3 连接池单例。

    连接池解决的问题：db.py 现在是「每次查询新建一条 TCP 连接 + 认证，
    用完立刻关」，一次 PG 连接握手大约 10-30ms。检查点是**每个节点执行完
    都要写一次**，一次对话走 6 个节点就是 6 次写，全走新连接会明显拖慢。
    连接池把连接复用起来，握手只在池初始化时发生。

    kwargs 里两个参数必须这么设：
      - autocommit=True：不让 psycopg3 发 BEGIN，这样的话每条 SQL 都是独立语句，PG 会自动提交；
        连接层再包一层事务会导致 setup() 建表卡住
      - prepare_threshold=0：关闭 psycopg3 的自动预编译语句缓存，
        否则配合 PgBouncer 等连接池中间件时会报 prepared statement 冲突

    Returns:
        ConnectionPool: 已打开的连接池，进程内全局共用。

    Raises:
        psycopg.OperationalError: PG 连不上时（密码错、端口错、服务没起）。
    """
    global _pool  # 声明要修改模块级变量 _pool；不写这行的话赋值会变成函数内的局部变量，池子就等于没保存

    # 外层快路径：已经初始化过就直接返回，不用抢锁
    # 此刻值：第一次调用时 _pool 是 None，跳过；之后调用时 _pool 是 ConnectionPool 对象，返回它
    if _pool is not None:
        return _pool

    with _POOL_LOCK:  # 加锁：同一时刻只允许一个线程进来建池子
        # 内层再查一次：等锁期间可能别的线程已经建好了池子
        if _pool is not None:
            return _pool

        _pool = ConnectionPool(
            conninfo=build_pg_uri(),       # 连接串，此刻值例："postgresql://postgres:postgres@127.0.0.1:15433/personal_assistant"
            min_size=PG_POOL_MIN_SIZE,     # 最少保持 1 条连接
            max_size=PG_POOL_MAX_SIZE,     # 最多 10 条连接
            timeout=PG_POOL_TIMEOUT,       # 借连接最多等 30 秒
            # 显式声明启动时就建连接。psycopg_pool 3.2 起不写这个参数会有弃用警告
            open=True,
            kwargs={
                # 不让 psycopg3 在连接层发 BEGIN：PostgresSaver 自己管理事务边界，
                # 连接层再包一层事务会让 setup() 的建表语句卡住不提交
                "autocommit": True,
                # 关闭预编译语句缓存（同连接重复 SQL 超 5 次后 psycopg3 会自动预编译）。
                # 将来前面若加 PgBouncer 等连接池中间件，预编译语句名字会串连接报错
                "prepare_threshold": 0,
            },
        )
        logger.info("PG 连接池已创建：max_size=%s", PG_POOL_MAX_SIZE)  # 此刻打印：PG 连接池已创建：max_size=10
        return _pool


def get_checkpointer() -> BaseCheckpointSaver:
    """懒加载 PostgresSaver 单例，供 build_graph() 编译图时使用。

    首次调用时会执行 setup()——PostgresSaver 自己建三张表：
      - checkpoints：每个节点执行后的 State 快照（主表）
      - checkpoint_blobs：大字段（消息列表、检索结果）单独存，避免主表膨胀
      - checkpoint_writes：中间写入记录，用于 interrupt 恢复时精确重放

    setup() 是幂等的（内部是 CREATE TABLE IF NOT EXISTS），
    但每次调用都要跑一遍 DDL 检查，所以只在单例初始化时做一次。

    Returns:
        BaseCheckpointSaver: PostgresSaver 实例。
            返回类型写基类而非 PostgresSaver，是为了让调用方
            （main_graph）不依赖具体实现，测试时能塞 MemorySaver。

    Raises:
        psycopg.OperationalError: PG 连不上时。
    """
    global _checkpointer  # 声明要修改模块级变量 _checkpointer

    # 外层快路径：已经初始化过就直接返回，不抢锁
    # 此刻值：第一次调用时是 None；之后是 PostgresSaver 对象
    if _checkpointer is not None:
        return _checkpointer

    with _CHECKPOINTER_LOCK:  # 加锁：同一时刻只允许一个线程进来初始化
        # 双检：等锁期间别的线程可能已经初始化完了
        if _checkpointer is not None:
            return _checkpointer

        # PostgresSaver 接受连接池：每次写检查点从池里借一条连接、写完还回去
        # 此刻值：传进去的是 get_pool() 返回的 ConnectionPool（池里有 1~10 条连接）
        saver = PostgresSaver(get_pool())

        # setup() 走的是 CREATE TABLE IF NOT EXISTS，可重复调用但每次都要跑 DDL，
        # 所以只在单例初始化时执行一次；失败（如 PG 连不上）会抛异常且不缓存坏实例
        # 此刻效果：PG 里建好 checkpoints / checkpoint_blobs / checkpoint_writes 三张表
        saver.setup()

        _checkpointer = saver  # 缓存成功初始化的 saver，下次直接返回
        logger.info("PostgresSaver 已初始化，检查点将持久化到 PostgreSQL")
        return _checkpointer


def reset_checkpointer() -> None:
    """清空检查点与连接池单例，关闭已有连接。仅供测试或热切配置使用。

    生产路径不应调用。测试里 patch 前先 reset 避免读到旧实例。
    关池子要用 pool.close()，不关会留下悬空连接把 PG 的
    max_connections 吃光（表现为「跑久了突然连不上数据库」）。
    """
    global _pool, _checkpointer  # 要重新赋值两个模块级变量，先声明

    # 顺序：先把 saver 引用置空，再关池子。反过来会留一个瞬间：
    # _checkpointer 还指向持着一个已关闭池子的 saver，别的线程拿到就会报错
    with _CHECKPOINTER_LOCK:
        _checkpointer = None  # 此刻值：从 PostgresSaver 对象 → None
        # 锁的获取顺序与 get_checkpointer() 一致（先 saver 锁、再 pool 锁），避免死锁
        with _POOL_LOCK:
            pool = _pool      # 把旧池子先拿出来，等下在锁外 close（此刻值例：ConnectionPool 对象或 None）
            _pool = None      # 清空全局引用，下次 get_pool() 会重建

    # close() 放在锁外：关闭连接可能要等几秒，别让其他线程干等锁
    if pool is not None:
        pool.close()  # 关闭池里所有物理连接（此刻效果：PG 那边这些连接被释放）


def checkpointer_health() -> dict[str, Any]:
    """检查点存储的健康状态，供 agent/health.py 的依赖检查汇总。

    执行一条最轻量的 SELECT 1 验证连接可用，并报告池的占用情况。
    健康检查必须**自己吞掉异常**返回 ok=False，不能往外抛——
    否则一个依赖挂了会让整个 /health 接口 500，运维就什么都看不到了。

    Returns:
        dict: 形如
            {"ok": True, "pool_size": 3, "pool_available": 2, "error": None}
            或 {"ok": False, "pool_size": 0, "pool_available": 0, "error": "..."}
    """
    try:
        pool = get_pool()  # 拿连接池单例，此刻值例：ConnectionPool（未初始化时这一步会创建它）

        # 最轻量的连通性验证：SELECT 1 不碰任何表，不受表结构影响
        # connection() 是上下文管理器：with 块结束时连接还给池子，而不是关闭；
        # timeout=3.0 是本次借连接的最长等待时间，不采用池的 30 秒
        with pool.connection(timeout=_HEALTH_CONN_TIMEOUT) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")  # 让 PG 执行一条最简单的查询
                cur.fetchone()           # 取出结果 (1,)；拿得到结果就说明连接可用

        # get_stats() 返回池的统计信息，此刻值例：{"pool_size": 2, "pool_available": 2, ...}
        stats = pool.get_stats()
        return {
            "ok": True,  # 走到这里说明 SELECT 1 成功
            "pool_size": int(stats.get("pool_size", 0) or 0),          # 池里总共几条连接，此刻值例：2
            "pool_available": int(stats.get("pool_available", 0) or 0), # 其中空闲几条，此刻值例：2
            "error": None,  # 没出错
        }
    except Exception as exc:
        # 健康检查就是要兜住一切异常：一个依赖挂了必须靠返回值报告，
        # 不能让异常把整个 /health 接口炸成 500，否则最需要诊断时反而看不到信息
        logger.warning("检查点健康检查失败: %s", exc)  # 此刻值例：检查点健康检查失败: connection refused
        return {
            "ok": False,
            "pool_size": 0,
            "pool_available": 0,
            "error": str(exc),  # 把异常转成字符串放进返回值，此刻值例："connection refused"
        }
