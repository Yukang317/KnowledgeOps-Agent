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

# 日志目录（项目根下的 logs/，已在 .gitignore 里）
LOG_DIR: Path = Path(__file__).resolve().parent / "logs"

# 主日志文件名，轮转后会变成 app.log.2026-09-15
LOG_FILE: Path = LOG_DIR / "app.log"

# 保留多少天的历史日志。ECS 磁盘不大，30 天足够回溯
LOG_RETENTION_DAYS: int = 30

# 控制台输出级别；文件始终记 INFO 及以上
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
    # TODO(human): 创建 LOG_DIR；配 structlog.configure(processors=[...])，
    #              链条顺序：merge_contextvars → add_log_level → TimeStamper(iso)
    #              → StackInfoRenderer → format_exc_info → 最后 ProcessorFormatter.wrap_for_formatter；
    #              再配标准 logging 的 root logger，挂两个 handler
    #              （TimedRotatingFileHandler + StreamHandler）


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
    # TODO(human): return structlog.get_logger(name)


def new_request_id() -> str:
    """生成一个新的请求 ID。

    用 uuid4 的前 8 位而不是完整的 36 位：日志里要肉眼扫，
    8 位十六进制有 40 亿种可能，对单机单用户的项目来说碰撞概率
    可以忽略，而短一点大大提升可读性。

    Returns:
        str: 8 位十六进制字符串，如 "a3f2c891"。
    """
    # TODO(human): return uuid.uuid4().hex[:8]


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
    # TODO(human): 没传就 new_request_id()，
    #              structlog.contextvars.bind_contextvars(request_id=rid)，返回 rid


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
    # TODO(human): structlog.contextvars.bind_contextvars(job_id=job_id)


def clear_context() -> None:
    """清空当前上下文的所有绑定变量。

    **必须在每个请求结束时调用**，否则上下文会泄漏到下一个请求——
    表现是「B 请求的日志里带着 A 请求的 request_id」，排查问题时
    能把人绕晕半天。

    FastAPI 的中间件里要放在 `finally` 块，保证抛异常时也清干净。
    """
    # TODO(human): structlog.contextvars.clear_contextvars()
