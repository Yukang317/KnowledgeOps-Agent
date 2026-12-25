"""Langfuse Cloud 最小接入（阶段 8.0b/8.1）。

只做一件事：配置了 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 时返回
LangChain CallbackHandler，没配置就返回 None（测试和无 key 环境不受影响）。
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_handler: Any = None


def is_langfuse_enabled() -> bool:
    """是否配置了 Langfuse Cloud 的 key。"""
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    )


def get_langfuse_handler() -> Any:
    """懒加载并缓存 LangChain CallbackHandler；未配置时返回 None。"""
    global _handler
    if not is_langfuse_enabled():
        return None

    if _handler is None:
        # 延迟 import：不带 key 的运行环境不需要初始化 langfuse 客户端
        from langfuse.langchain import CallbackHandler

        _handler = CallbackHandler()
        host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"
        logger.info("Langfuse 已启用：%s", host)
    return _handler


def reset_langfuse_handler() -> None:
    """测试用：清空缓存的 handler。"""
    global _handler
    _handler = None
