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

# Langfuse Cloud 最小接入：配置了 LANGFUSE_* key 才返回 CallbackHandler，否则 None
from agent.langfuse_setup import get_langfuse_handler

# 阶段 8.0a：成本熔断 + 记账（都在 agent/llm_usage.py 里，这里导入后在 invoke_llm 里调用）
from agent.llm_usage import (
    # 一次调用的用量快照 dataclass：此刻值例 UsageRecord(model="deepseek-chat", prompt_tokens=1000, ...)
    UsageRecord,
    # 熔断检查：内部 today_cost() 查今日累计，>= budget（默认 0.5 元）就抛 BudgetExceededError
    check_daily_budget,
    # token 数 → 人民币：estimate_cost(1000, 800, 500) → 0.00456（元）
    estimate_cost,
    # 从 AIMessage 抠 (prompt_tokens, cache_hit_tokens, completion_tokens)：此刻值例 (1000, 800, 500)
    extract_usage,
    # 把 UsageRecord 写进 PG 的 llm_usage 表；内部吞掉所有异常只记 WARNING，不往外抛
    record_usage,
)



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
    """判断异常是否值得重试（如可以重试的网络抖动 / 限流 / 超时）。

    不重试 4xx 业务错误（如 API Key 错、内容违规、超预算），因为重试也救不了。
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
    session_id: str | None = None,  # 新增：来源会话 ID，写进 llm_usage 表便于归因；不传就是 None
    node_name: str | None = None,   # 新增：来源节点名（router/task_planner/…）；不传就是 None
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
    # 熔断检查放在函数最开头：超预算时连 LLM 单例都不用初始化（get_llm() 不会被调用）、请求根本不发出去。
    # 它位于 _invoke_with_retry（被 @retry 包住的那层）外面，所以 tenacity 重试 3 次时只查这一次 PG。
    # 此刻行为：今天已花 0.523 元 >= 预算 0.5 元 → 这里抛 BudgetExceededError，后面的代码不会执行
    check_daily_budget()

    # 用传入的 model（测试 mock）或全局单例；此刻值：model=None → llm=ChatOpenAI 单例
    llm = model if model is not None else get_llm()

    try:
        # 把返回值先接住，不再直接 return——后面要拿它记账
        # 此刻值例：response = AIMessage(content="你好", usage_metadata={"input_tokens": 1000, "output_tokens": 500, ...})
        # _invoke_with_retry 内部就是 model.invoke(messages, **kwargs)，外加 @retry 自动重试
        langfuse_handler = get_langfuse_handler()  # 未配置 LANGFUSE_* 时是 None，不改变原有调用
        call_kwargs = dict(kwargs)
        if langfuse_handler is not None:
            call_kwargs.setdefault(
                "config",
                {
                    # 把这次调用上报到 Langfuse Cloud（异步）
                    "callbacks": [langfuse_handler],
                    "metadata": {
                        "session_id": session_id or "",
                        "node_name": node_name or "",
                    },
                },
            )
        response = _invoke_with_retry(llm, messages, **call_kwargs)
    except Exception as exc:
        # 不可重试的异常：记录后原样抛出，由上层节点决定如何降级
        # 此刻值例：exc=ValueError("invalid api key") → _is_retryable 返回 False → 记 ERROR 后 raise
        if not _is_retryable(exc):
            logger.error("LLM 调用失败（不可重试）: %s", exc)
        raise  # 裸 raise：把 # 上面的原异常原样向上抛（调用方节点用 try 降级）

    # 只有成功拿到 response 才走到这里记账（调用失败就不写记录）
    try:
        # extract_usage 返回三元组（输入总数, 缓存命中数, 输出数）；此刻值示例：(1000, 800, 500)
        prompt_tokens, cache_hit_tokens, completion_tokens = extract_usage(response)
        # 按价目表折成人民币；此刻值示例：(1000, 800, 500) → 0.00456 元
        cost_yuan = estimate_cost(prompt_tokens, cache_hit_tokens, completion_tokens)
        # record_usage 内部已吞异常；这里构造 UsageRecord 并写入 PG 的 llm_usage 表
        # 此刻插入的行例：("deepseek-chat", 1000, 800, 500, 0.00456, "sess-123", "router")
        record_usage(
            UsageRecord(
                # 真实 ChatOpenAI 有 model_name="deepseek-chat"；测试假 model 可能没有该属性 → getattr 返回 None
                # → or 后面回退 Config.LLM_MODEL（此刻值例："deepseek-chat"）
                model=getattr(llm, "model_name", None) or Config.LLM_MODEL,
                prompt_tokens=prompt_tokens,          # 此刻值例：1000
                cache_hit_tokens=cache_hit_tokens,    # 此刻值例：800
                completion_tokens=completion_tokens,  # 此刻值例：500
                cost_yuan=cost_yuan,                  # 此刻值例：0.00456
                session_id=session_id,                # 此刻值例："sess-123" 或 None（没传）
                node_name=node_name,                  # 此刻值例："router" 或 None（没传）
            )
        )
    except Exception as exc:
        # 额外兜一层：record_usage 自己不会抛，但 extract_usage / estimate_cost
        # 万一意外出错，回复已经拿到了，绝不能让统计把成功对话变成失败
        logger.warning("LLM 用量记账失败（已忽略）: %s", exc)

    # 把原始响应原样返回，调用方行为不变；此刻返回值例：AIMessage(content="你好", ...)
    return response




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