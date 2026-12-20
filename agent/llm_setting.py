"""
LLM 单例与调用封装 — 8.0a 硬前提

架构位置：
  所有 Agent 节点（router / result_synthesis / task_planner / tool_execute 循环判定 …）
  不再从 main_graph 的闭包适配层注入 model，而是统一调用本模块的 get_llm() 拿单例。

  数据流：
    .env（DEEPSEEK_API_KEY 等）
      → rag.config.Config
      → get_llm() 懒加载 ChatModel 单例
      → invoke_llm() 带 tenacity 重试 + 超时
      → 各节点拿到 AIMessage 后继续写 State / PG

  测试时 monkeypatch 目标：
    patch("agent.llm_setting.get_llm", return_value=mock_llm)
    或 reset_llm() 清空缓存后注入
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from openai import APIConnectionError, APITimeoutError, RateLimitError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from rag.config import Config

logger = logging.getLogger(__name__)

# ── 重试 / 超时参数（后续可迁到 Config，8.0a 先放这里）────────────

# 单次 HTTP 请求超时（秒）；DeepSeek 偶尔慢，30s 够用
LLM_TIMEOUT_SEC: float = float(os.getenv("LLM_TIMEOUT_SEC", "30"))

# 最多重试几次（不含首次）—— 共最多 3 次调用
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "2"))

# tenacity 指数退避：1s → 2s → 4s，上限 10s
LLM_RETRY_WAIT_MIN: float = float(os.getenv("LLM_RETRY_WAIT_MIN", "1"))
LLM_RETRY_WAIT_MAX: float = float(os.getenv("LLM_RETRY_WAIT_MAX", "10"))

# 模块级单例缓存；None 表示尚未初始化
_llm: BaseChatModel | None = None


def get_llm() -> BaseChatModel:
    """懒加载 LLM 单例，整个 Agent 进程共用同一实例。

    配置来源与 RagService 一致，全部从 rag.config.Config 读取，
    不额外引入新的环境变量名（DEEPSEEK_API_KEY / DEEPSEEK_MODEL 等）。
    
    Returns:
        BaseChatModel: LangChain ChatModel，底层走 OpenAI 兼容 API（DeepSeek）。

    Raises:
        ValueError: API Key 未配置时立即失败，避免跑到一半才报错。
    """
    global _llm

    # 已初始化则直接返回，保证全图只有一个 LLM 实例（省连接、配置一致）
    if _llm is not None:
        return _llm

    # 启动时校验 Key，比等到第一次 invoke 失败更容易排查
    if not Config.LLM_API_KEY:
        raise ValueError(
            "DEEPSEEK_API_KEY 未配置，请在 personal_assistant/.env 中设置"
        )

    # init_chat_model 是 LangChain 统一入口；model_provider="openai" 表示兼容 OpenAI 协议
    _llm = init_chat_model(
        model=Config.LLM_MODEL,
        model_provider="openai",
        base_url=Config.LLM_BASE_URL,
        api_key=Config.LLM_API_KEY,
        temperature=Config.LLM_TEMPERATURE,
        timeout=LLM_TIMEOUT_SEC,  # 传给底层 httpx，单次请求超时。设置为30s
    )

    return _llm

def reset_llm() -> None:
    """清空单例缓存，仅供单元测试或热切换配置时使用。

    生产路径不应调用；测试里 patch 前可先 reset_llm() 避免读到旧实例。
    """
    global _llm
    _llm = None

def _is_retryable(exc: BaseException) -> bool:
    """判断异常是否值得重试（网络抖动 / 限流 / 超时）。

    不重试 4xx 业务错误（如 invalid_api_key），那些重试也救不了。
    """
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True

    # LangChain 有时把底层 openai 异常包在 ExceptionGroup / 通用 Exception 里
    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    
    return False

# tenacity 装饰器：只捕获「可重试」异常，打日志后指数退避
@retry(
    reraise=True,                                  # 三次都失败后抛出原始错误
    stop=stop_after_attempt(LLM_MAX_RETRIES + 1),  # 最多（首次 + 重试 2 次）
    wait=wait_exponential(
        multiplier=1,
        min=LLM_RETRY_WAIT_MIN,
        max=LLM_RETRY_WAIT_MAX, # 指数退避、最多不超 10 秒
    ),
    # 超时、连不上、被限流时重试；其他异常不重试，原样抛出
    retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError)),
    # 每次准备睡觉再试之前，记一条 WARNING 日志
    before_sleep=before_sleep_log(logger, logging.WARNING),
)
def _invoke_with_retry(model: BaseChatModel, messages: list[BaseMessage], **kwargs: Any):
    """内部：带重试的 model.invoke，不对外直接暴露。"""
    return model.invoke(messages, **kwargs)


def invoke_llm(
    messages: list[BaseMessage],
    *,
    model: BaseChatModel | None = None,
    **kwargs: Any,
):
    """项目统一的 LLM 调用入口：单例 + 重试 + 超时。

    各节点应优先用此函数，而不是裸 model.invoke(),
    这样 8.0a 的「LLM 500 优雅降级」和后续 llm_usage 埋点只需改一处。
    此函数只执行一次，即invoke_llm 自身不循环。

    Args:
        messages: LangChain 消息列表（SystemMessage / HumanMessage / …）
        model: 可选，测试时传入 mock；默认 get_llm()
        **kwargs: 透传给 model.invoke（如 temperature 覆盖）

    Returns:
        model.invoke 的返回值，通常是 AIMessage

    Raises:
        APITimeoutError / APIConnectionError / RateLimitError: 重试耗尽后抛出
        其他异常: 不重试，直接抛出（如认证失败、内容审核拒绝）
    """
    llm = model if model is not None else get_llm()

    try:
        return _invoke_with_retry(llm, messages, **kwargs)
    except Exception as exc:
        # 不可重试的异常：记录后原样抛出，由上层节点决定如何降级
        if not _is_retryable(exc):
            logger.error("LLM 调用失败（不可重试）: %s", exc)
        raise

def invoke_llm_safe(
    messages: list[BaseMessage],
    *,
    model: BaseChatModel | None = None,
    fallback: str = "抱歉，AI 服务暂时不可用，请稍后再试。",
    **kwargs: Any,
) -> str:
    """安全版调用：失败也不抛异常，直接返回一句兜底文案( fallback 字符串)；失败了不该让整个流程崩。

    适用于 tool_execute 里的「是否继续循环」等辅助判定，
    判失败时应该 STOP 而不是让整个 Graph 崩溃。

    Args:
        messages: 同上
        model: 可选 mock
        fallback: 失败时返回的固定文案
        **kwargs: 透传 invoke

    Returns:
        str: AIMessage.content 或 fallback
    """
    try:
        response = invoke_llm(messages, model=model, **kwargs)
        content = getattr(response, "content", None)
        if content is None:
            return str(response)
        return str(content)
    except Exception as exc:
        logger.warning("invoke_llm_safe 降级: %s", exc)
        return fallback