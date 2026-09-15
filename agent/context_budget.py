"""
上下文 token 预算工具 — 阶段 7.2 新增模块

本模块是纯工具层（不调 LLM），供 load_context / memory_update / 各 synthesis 节点共用。

数据流位置：
  load_context（Graph 入口）
    → 读本模块的 get_context_budget() 决定 memory / history 各分多少字符
    → 把裁剪后的 history_messages、memory_context 写入 State
  tool_execute / task_step_executor（执行中）
    → 工具结果写入 State，体积可能很大
  result_synthesis / task_aggregate（合成时）
    → 可调用 get_tool_result_budget() 限制塞进 prompt 的工具结果长度
  memory_update（Graph 末尾）
    → merge 后若仍超 MAX_MEMORY_CHARS，走 LLM 摘要（在 memory_update.py，不在本文件）
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

# ── 常量 ──────────────────────────────────────────────────────

# 三区合计字符上限（约 1500 token，预留给 system prompt + 用户问题 + 模型回复）
DEFAULT_TOTAL_CHAR_BUDGET: int = 6000

# 各模式三区占比（memory + history + tool = 1.0）
# - default：普通 chat / 单工具，历史对话最重要
# - task：Plan-and-Execute 多步，工具结果（step_results）占大头
# - inspire：发散检索证据多，tool 区同样偏大
BUDGET_RATIOS: dict[str, dict[str, float]] = {
    "default": {"memory": 0.15, "history": 0.55, "tool": 0.30},
    "task": {"memory": 0.10, "history": 0.20, "tool": 0.70},
    "inspire": {"memory": 0.10, "history": 0.25, "tool": 0.65},
    "general_chat": {"memory": 0.20, "history": 0.70, "tool": 0.10},
    "use_tool": {"memory": 0.15, "history": 0.45, "tool": 0.40},
}

# 历史消息硬上限（条数），防止单条超长消息绕过字符预算
MAX_HISTORY_MESSAGES: int = 30


@dataclass(frozen=True)
class ContextBudget:
    """三区字符预算，由 get_context_budget() 生成。"""

    total: int
    memory: int
    history: int
    tool: int

def estimate_chars(text: str) -> int:
    """估算文本字符数（本项目的 token 代理）。

    Args:
        text: 任意字符串

    Returns:
        字符数；空串返回 0
    """
    return len(text)


def messages_char_count(messages: list[BaseMessage]) -> int:
    """累计一组 LangChain 消息的字符数。

    Args:
        messages: HumanMessage / AIMessage 列表

    Returns:
        所有 message.content 长度之和
    """
    total = 0
    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            total += len(content)
        else:
            # 多模态等非常规 content，保守用 str() 长度
            total += len(str(content))
    return total


def normalize_budget_mode(intent: str | None) -> str:
    """把 router 的 intent 映射到 BUDGET_RATIOS 的 key。

    load_context 在 intent_route 之前运行，可读取**上一轮**留在 State 里的 intent
    作为预算提示；首轮无 intent 时用 default。

    Args:
        intent: StateField.INTENT 的值，可能为 None / 空串

    Returns:
        BUDGET_RATIOS 中存在的 mode 名
    """
    mode = (intent or "").strip()
    if mode in BUDGET_RATIOS:
        return mode
    return "default"


def get_context_budget(
    mode: str = "default",
    total: int = DEFAULT_TOTAL_CHAR_BUDGET,
) -> ContextBudget:
    """按模式分配 memory / history / tool 三区字符预算。

    Args:
        mode: 意图模式，见 normalize_budget_mode()
        total: 三区合计字符上限

    Returns:
        ContextBudget 实例
    """
    ratios = BUDGET_RATIOS.get(mode, BUDGET_RATIOS["default"])
    memory = int(total * ratios["memory"])
    history = int(total * ratios["history"])
    # 余量给 tool，避免 int 截断导致三区之和 < total
    tool = total - memory - history
    return ContextBudget(total=total, memory=memory, history=history, tool=tool)


def trim_to_char_budget(
    text: str,
    max_chars: int,
    suffix: str = "\n\n...（已截断）",
) -> str:
    """硬裁剪文本到字符上限（LLM 摘要失败时的兜底）。

    Args:
        text: 原始文本
        max_chars: 字符上限（含 suffix）
        suffix: 截断提示，会占用预算

    Returns:
        裁剪后的文本；未超限则原样返回（不强制加换行）
    """
    stripped = text.strip()
    if estimate_chars(stripped) <= max_chars:
        return stripped

    # 为 suffix 预留空间
    cut_len = max_chars - len(suffix)
    if cut_len < 0:
        cut_len = 0
    return stripped[:cut_len].rstrip() + suffix


def select_recent_messages_within_budget(
    messages: list[BaseMessage],
    max_chars: int,
    max_count: int = MAX_HISTORY_MESSAGES,
) -> list[BaseMessage]:
    """从最新消息往前取，直到字符预算或条数上限。

    Args:
        messages: 时间升序的消息列表
        max_chars: history 区字符预算
        max_count: 最多保留条数

    Returns:
        裁剪后的子列表（仍为时间升序）
    """
    if not messages:
        return []

    selected: list[BaseMessage] = []
    used = 0

    # 从最新往最旧遍历，再 reverse 回升序
    for msg in reversed(messages):
        if len(selected) >= max_count:
            break
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        msg_len = len(content)
        # 已有消息 + 本条会超预算，且已有至少一条 → 停止
        if selected and used + msg_len > max_chars:
            break
        selected.append(msg)
        used += msg_len

    selected.reverse()
    return selected


def format_messages_for_summary(messages: list[BaseMessage]) -> str:    
    """把消息列表格式化成「用户/助手」对话文本，供 LLM 摘要历史用。

    Args:
        messages: LangChain 消息列表

    Returns:
        多行纯文本
    """
    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "用户"
        elif isinstance(msg, AIMessage):
            role = "助手"
        else:
            role = "系统"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        lines.append(f"{role}：{content}")
    return "\n".join(lines)


def get_tool_result_budget(mode: str = "default") -> int:
    """返回 tool 区字符预算，供 synthesis / aggregate 节点裁剪工具结果。

    Args:
        mode: 意图模式，见 normalize_budget_mode()

    Returns:
        tool 区 max_chars
    """
    return get_context_budget(mode=mode).tool