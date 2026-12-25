"""
结构化日志基线 — 阶段 8.0b（必须在 8.1 灌库 Agent 开工前完成）

## 现在的问题

项目里每个模块都是 `logger = logging.getLogger(__name__)` + 默认配置，
输出是纯文本，一行一句话。单线程调试时够用，但阶段 8.1 的灌库 Agent
是**异步任务**：你上传一个文件，Agent 在后台跑 intake → analyze →
propose → 暂停等你确认 → apply → commit → verify，中间穿插着 LLM 调用、
Milvus 写入、MinIO 上传。

这时候日志会变成一锅粥：多个任务的日志交错在一起，你想查「刚才那个
文件到底卡在哪一步」，只能靠肉眼在几百行里找。

## 解决办法：两个关联 ID + 机器可读格式

    request_id   一次 HTTP 请求的唯一 ID，在 FastAPI 中间件里生成
    job_id       一次灌库任务的唯一 ID，在任务创建时生成

这两个 ID 一旦绑定到上下文，**之后所有日志自动带上它们**，
不需要每个函数都手动传参。查问题时：

    cat logs/app.log | jq 'select(.job_id == "abc123")'

一条命令就能把一次灌库任务的全部日志捞出来，按时间排好。

## 为什么是 structlog 而不是标准 logging

标准 logging 要给每条日志带上下文，只能靠 `extra={...}` 一层层手动传，
或者自己写 Filter 塞 ThreadLocal。structlog 的 `contextvars` 支持是
原生的，而且 `bind_contextvars` 对 asyncio 友好——FastAPI 是异步的，
用 threading.local 会串台（一个线程跑多个协程，上下文会互相覆盖）。

## 数据流

    app.py 启动
      → setup_logging() 配好 structlog + 标准 logging 的桥接
      → FastAPI 中间件对每个请求调 bind_request_id()
      → 业务代码照常 logger.info("xxx")，自动带上 request_id
      → 输出到 logs/app.log（JSON，按天轮转）+ 控制台（彩色人读格式）
      → 请求结束时 clear_context() 清掉，避免污染下一个请求

## 参考项目的反面教材（阶段 8 方案里点名要超越的）

    mildoc：logger 全叫 default，basicConfig + shell 重定向，无轮转
            → 跑三个月日志文件 10GB，磁盘满了服务挂掉

所以这里必须做到：模块化 logger 命名 + 按天轮转 + 保留天数上限。

依赖安装：
    uv add structlog

⚠️ 这个文件放在项目根目录而不是 agent/ 或 rag/ 下，
   因为 agent、rag、app.py 三边都要用它，放在任何一个子包里都会造成
   奇怪的依赖方向（rag 不应该 import agent 的东西）。
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import uuid
from pathlib import Path
from typing import Any

import structlog

# ── 日志参数 ──────────────────────────────────────────────────────

# 日志目录：Path(__file__) 是当前文件 /root/assistant/personal_assistant/logging_setup.py；
# .resolve() 转绝对路径；.parent 取所在目录；再拼 "logs"
# 此刻值：PosixPath('/root/assistant/personal_assistant/logs')
LOG_DIR: Path = Path(__file__).resolve().parent / "logs"

# 主日志文件名（当前正在写的那一个）；轮转后会改名成 app.log.2026-12-24 这种历史文件
# 此刻值：PosixPath('/root/assistant/personal_assistant/logs/app.log')
LOG_FILE: Path = LOG_DIR / "app.log"

# 保留多少天的历史日志：最多留 30 个旧文件，第 31 个出现时自动删最老的
# 此刻值：30（ECS 磁盘不大，30 天足够回溯）
LOG_RETENTION_DAYS: int = 30

# 控制台（终端）最低显示级别：logging.INFO 的数值是 20（DEBUG=10 / INFO=20 / WARNING=30 / ERROR=40）
# 文件最低级别由 setup_logging(level=...) 参数决定
CONSOLE_LEVEL: int = logging.INFO


def setup_logging(*, level: int = logging.INFO, json_to_file: bool = True) -> None:
    """配置全局日志系统。只应在进程启动时调用一次（app.py 里）。

    要同时满足两个互相矛盾的需求：
      - **人看**：开发时在终端里要能一眼读懂，最好有颜色和缩进
      - **机器看**：线上文件里要是 JSON，方便 jq 过滤和将来接日志系统

    解决办法是配两个 handler，同一条日志渲染两次、去两个地方。

    structlog 的处理器链（processors）是**顺序执行的流水线**，
    每个处理器接收上一个的输出。顺序错了会出现「时间戳没加上」
    或者「上下文变量丢了」这类问题，所以链条顺序不能随便调。

    Args:
        level: 文件日志的最低级别。
        json_to_file: 文件里是否用 JSON 格式。调试时可以设 False 看人读格式。
    """
    # 1. 建日志目录：parents=True 父目录不存在也一起建；exist_ok=True 目录已存在也不报错
    #    此刻值：/root/assistant/personal_assistant/logs（不存在就新建，存在就什么都不做）
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # 2. 每条日志先经过的处理器链（「处理器」= 接收事件字典、改完传给下一个的函数）
    #    示例事件：log.info("文档已索引", object_key="docs/a.md", chunks=12) 且上下文绑了 request_id="abc12345"
    #    初始字典：{"event": "文档已索引", "object_key": "docs/a.md", "chunks": 12}
    shared_processors: list[Any] = [
        # 把 contextvars 里的 request_id / job_id 合进事件 → 字典变成
        # {"event": ..., "object_key": ..., "chunks": 12, "request_id": "abc12345", "job_id": "job-001"}
        # 必须放最前面：后面的处理器要看到这些字段
        structlog.contextvars.merge_contextvars,
        # 加 logger 字段（这条日志来自哪个模块，此刻值例："test.mod"）
        structlog.stdlib.add_logger_name,
        # 加 level 字段（级别，此刻值例："info"）
        structlog.processors.add_log_level,
        # 加 timestamp 字段（ISO 8601 时间，此刻值例："2026-12-24T12:20:25.742242Z"）
        structlog.processors.TimeStamper(fmt="iso"),
        # 有 stack_info（调用栈信息）时附上；没有就什么也不加
        structlog.processors.StackInfoRenderer(),
        # 有异常时把 traceback 转成字符串放进 event；没有异常就不动
        structlog.processors.format_exc_info,
    ]

    # 3. 文件输出的最后一步渲染器：json_to_file=True → JSON 一行一条（中文原样输出，不转成 \uXXXX）
    #    此刻值：JSONRenderer(ensure_ascii=False)；若 json_to_file=False → 无颜色的纯文本
    file_renderer = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if json_to_file
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    # 4. 两个 ProcessorFormatter（「排版器」）：负责把事件字典渲染成最终的一行文本
    #    foreign_pre_chain：给不是 structlog 写的日志（项目旧代码的 logging.getLogger + 第三方库）
    #    先跑同一串 shared_processors，补齐 level / timestamp / logger 字段，再进 processors
    file_formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            # 去掉 structlog 内部用的 _record / _from_structlog 等键，不写进最终 JSON
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            # 最后一步：dict → JSON 字符串，此刻值例：'{"event": "文档已索引", "level": "info", ...}'
            file_renderer,
        ],
    )
    console_formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            # 最后一步：dict → 带颜色的终端文本，此刻值例："2026-12-24T12:20:25Z [info] 文档已索引 ..."
            structlog.dev.ConsoleRenderer(colors=True),
        ],
    )

    # 5. 两个 handler（「handler」= 日志最终写到哪）
    #    文件 handler：每天午夜自动把 app.log 改名成 app.log.2026-12-24，再新建空的 app.log 继续写
    file_handler = logging.handlers.TimedRotatingFileHandler(
        filename=str(LOG_FILE),          # 当前写入文件，此刻值 "/root/assistant/personal_assistant/logs/app.log"（要字符串）
        when="midnight",                 # 轮转时机：每天半夜 00:00
        backupCount=LOG_RETENTION_DAYS,  # 此刻值 30：最多保留 30 个历史文件，超出的自动删最老的
        encoding="utf-8",                # 写文件用 UTF-8，中文不乱码
        delay=True,                      # 第一次真的写日志时才打开文件（只 import 不会建空 app.log）
    )
    file_handler.setLevel(level)                # 文件最低记录级别，此刻值 20（logging.INFO）
    file_handler.setFormatter(file_formatter)   # 挂上 JSON 排版器

    #    控制台 handler：写到终端 stderr（不混进 stdout 的数据输出）
    console_handler = logging.StreamHandler(sys.stderr)  # sys.stderr 是进程的标准错误输出流
    console_handler.setLevel(CONSOLE_LEVEL)              # 此刻值 20（logging.INFO）
    console_handler.setFormatter(console_formatter)      # 挂上彩色文本排版器

    # 6. 标准 logging 的根 logger（名字是 "root"，全项目所有 logger 的总出口）
    root = logging.getLogger()          # 不传名字 → 拿到根 logger，此刻值：<RootLogger root (DEBUG)>
    root.setLevel(logging.DEBUG)        # 此刻值 10（DEBUG）：总出口放开，具体级别交给两个 handler 各自过滤
    root.handlers.clear()               # 先清空旧 handler，重复调用 setup_logging 也不会一条日志打印两遍
    root.addHandler(file_handler)       # 挂 1 号输出：文件（JSON）
    root.addHandler(console_handler)    # 挂 2 号输出：控制台（彩色文本）

    # 7. 全局配置 structlog
    structlog.configure(
        # 主处理链：shared_processors 之后接 wrap_for_formatter（最后一步固定：把事件交给上面的排版器）
        processors=shared_processors + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        # logger 走标准 logging 的 LoggerFactory：日志会进入 root logger → 触发上面挂的两个 handler
        logger_factory=structlog.stdlib.LoggerFactory(),
        # wrapper_class 决定 get_logger() 返回的对象类型（BoundLogger，带 .info/.warning 等方法）
        wrapper_class=structlog.stdlib.BoundLogger,
        # 不缓存 logger（默认 False）：测试里多次 setup_logging 换配置能立即生效
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> Any:
    """获取一个带模块名的 structlog logger。

    替代各模块里的 `logging.getLogger(__name__)`。用法不变：

        from logging_setup import get_logger
        logger = get_logger(__name__)
        logger.info("文档已索引", object_key=key, chunks=12)

    注意 structlog 的调用风格：**额外信息用关键字参数传，不要拼进消息字符串**。
    写成 `logger.info(f"文档 {key} 已索引")` 的话，key 就被埋进一整行文本里，
    jq 没法按它过滤了。写成关键字参数，它在 JSON 里就是一个独立字段。

    Args:
        name: 模块名，一律传 `__name__`。

    Returns:
        structlog 的 BoundLogger。
    """
    # structlog.get_logger(name) 返回一个 BoundLogger；name（此刻值例："agent.router"）会作为
    # 日志的 logger 字段（由 setup_logging 里的 add_logger_name 处理器写进 JSON）
    return structlog.get_logger(name)


def new_request_id() -> str:
    """生成一个新的请求 ID。

    用 uuid4 的前 8 位而不是完整的 36 位：日志里要肉眼扫，
    8 位十六进制有 40 亿种可能，对单机单用户的项目来说碰撞概率
    可以忽略，而短一点大大提升可读性。

    Returns:
        str: 8 位十六进制字符串，如 "a3f2c891"。
    """
    # uuid.uuid4() 随机生成一个 UUID，此刻值例：UUID('a3f2c891-1b2c-4d5e-8f90-123456789abc')
    # .hex 去掉横线得到 32 位十六进制字符串 'a3f2c8911b2c...'；[:8] 取前 8 位 → 此刻返回值例："a3f2c891"
    return uuid.uuid4().hex[:8]


def bind_request_id(request_id: str | None = None) -> str:
    """把 request_id 绑进当前上下文，之后所有日志自动带上它。

    在 FastAPI 中间件里调用：

        @app.middleware("http")
        async def add_request_id(request, call_next):
            rid = bind_request_id()
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid   # 回传给前端便于报障
            clear_context()
            return response

    把 ID 回写进响应头是个小技巧：用户报障时截图里就带着 ID，
    你直接拿它去 grep 日志，不用问「你大概几点操作的」。

    Args:
        request_id: 指定 ID；None 则自动生成。
            外部调用方（比如将来的网关）可能已经带了 ID，这时候要沿用
            它传来的，才能把两边的日志串成一条链。

    Returns:
        str: 实际绑定的 request_id。
    """
    # request_id 没传（None）→ 调 new_request_id() 生成 8 位；传了（例 "gw-7d1a2b"）→ 直接用传进来的
    # 此刻值：request_id=None → rid="a3f2c891"；request_id="gw-7d1a2b" → rid="gw-7d1a2b"
    rid = request_id or new_request_id()
    # 放进 contextvars：当前异步上下文里之后所有日志自动带 request_id=rid
    # 此刻值示例：日志事件字典里会多出 {"request_id": "a3f2c891"}
    structlog.contextvars.bind_contextvars(request_id=rid)
    return rid  # 返回绑定值，中间件拿它写进响应头 X-Request-ID


def bind_job_id(job_id: str) -> None:
    """把灌库任务 ID 绑进当前上下文。

    阶段 8.1 的灌库 Agent 每个任务一个 job_id，从 intake 到 verify
    横跨多个节点和可能几小时的 HITL 等待。绑上之后，这个任务产生的
    所有日志——包括子图节点里、LLM 调用里、Milvus 写入里的——
    全都自动带上同一个 job_id。

    与 request_id 的关系：一次上传请求（request_id）会创建一个
    灌库任务（job_id），但任务后续的执行发生在别的请求里（用户点确认）
    甚至没有请求（后台 backfill）。所以两个 ID 是**多对多**的，
    要分开存，不能合并成一个。

    Args:
        job_id: 任务 ID，由任务创建方生成（方案里定的是稳定 UUID5）。
    """
    # 只绑 job_id、不动已有的 request_id；此刻值例：上下文变成
    # {"request_id": "a3f2c891", "job_id": "job-001"}，两条字段会同时进日志
    structlog.contextvars.bind_contextvars(job_id=job_id)


def clear_context() -> None:
    """清空当前上下文的所有绑定变量。

    **必须在每个请求结束时调用**，否则上下文会泄漏到下一个请求——
    表现是「B 请求的日志里带着 A 请求的 request_id」，排查问题时
    能把人绕晕半天。

    FastAPI 的中间件里要放在 `finally` 块，保证抛异常时也清干净。
    """
    # 清空当前上下文绑定的所有变量（request_id / job_id 等）；此刻值：清之前是
    # {"request_id": "a3f2c891", "job_id": "job-001"}，清之后是 {}
    structlog.contextvars.clear_contextvars()
