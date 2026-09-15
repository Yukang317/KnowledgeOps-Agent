"""
上下文加载节点 — 加载历史消息 + 读取 MEMORY.md

在 Graph 中作为第一个节点，为后续节点准备上下文数据。
流：PG 加载最近 20 条历史消息 → 读取 MEMORY.md 文件 → 组装到 State。
数据流（Graph 入口）：
  State（含 session_id、上一轮 intent）
    → get_context_budget() 按 intent 分配 memory/history 预算
    → PG 拉全量历史 → 超 history 预算时：旧消息 LLM 摘要 + 保留最近 N 条原文
    → 读 MEMORY.md → 未超限原样 / 超限走 truncate_memory（LLM 摘要，复用 memory_update）
    → 写回 history_messages + memory_context
"""

from __future__ import annotations

from agent.state import MainState, StateField
import os
from db import load_messages as db_load_messages
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent.context_budget import (
    format_messages_for_summary,            # 对消息列表做字符预算裁剪，返回新列表
    get_context_budget,                     # 按 intent 分配 memory/history 预算
    messages_char_count,                    # 计算消息列表总字符数
    normalize_budget_mode,                  # 根据 intent 规范化预算模式（"strict"/"loose"），每个模式给 memory / history / tool分配了不同比例
    select_recent_messages_within_budget,   # 在预算内选择最近的消息
    trim_to_char_budget,                    # 按字符数裁剪消息列表
)
from agent.nodes.memory_update import truncate_memory

# ── 常量 ──────────────────────────────────────────────────────

MEMORY_PATH: str = "/root/assistant/personal_assistant/memory/MEMORY.md"

# 从 PG 最多拉多少条再做预算裁剪（比旧版 MAX_HISTORY=20 放宽，真正裁剪交给 budget）
MAX_HISTORY_FETCH: int = 100

# 被丢弃的旧消息总字符低于此阈值，不调 LLM 摘要（省 token）
HISTORY_SUMMARIZE_MIN_CHARS: int = 400

# 历史摘要在 history 预算里最多占用的比例
HISTORY_SUMMARY_RATIO: float = 0.35


HISTORY_SUMMARIZE_SYSTEM = """你是会话摘要器，负责把较早的对话压缩成简短摘要。
## 输出规则
1. 只输出摘要正文，不要标题、不要代码块
2. 保留：用户目标、已达成共识、关键事实、未解决的问题
3. 删除：寒暄、重复、细枝末节
4. 控制在 {max_chars} 字符以内
5. 用第三人称或「用户/助手」叙述均可，务必简洁
"""

HISTORY_SUMMARIZE_USER = """请摘要以下较早的对话：

{conversation}

摘要："""


# ── 工具函数 ──────────────────────────────────────────────────

def _pg_dicts_to_langchain(messages: list[dict]) -> list[BaseMessage]:
    """把 PG 返回的 dict 列表转成 LangChain 消息对象。

    Args:
        messages: db_load_messages 返回值，每项含 role / content

    Returns:
        时间升序的 HumanMessage / AIMessage 列表
    """
    result: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            result.append(AIMessage(content=content))
    return result

def compress_history_with_llm(
    dropped_messages: list[BaseMessage],
    model: BaseChatModel,
    max_chars: int,
) -> str:
    """把被预算裁掉的旧消息压缩成一段摘要文本。
    
    Args:
        dropped_messages: 时间升序，已从 history 区剔除的旧消息
        model: LangChain ChatModel
        max_chars: 摘要字符上限

    Returns:
        摘要字符串；失败或消息太短时返回空串
    """
    # 被上下文预算裁掉的旧消息
    if not dropped_messages:
        return ""

    # 把旧消息列表拼接成一个字符串
    conversation = format_messages_for_summary(dropped_messages)
    if len(conversation) < HISTORY_SUMMARIZE_MIN_CHARS:
        # 旧消息太少，不值得调 LLM
        return ""

    # 旧消息太长，调 LLM 摘要
    system_prompt = HISTORY_SUMMARIZE_SYSTEM.format(max_chars=max_chars)
    user_prompt = HISTORY_SUMMARIZE_USER.format(conversation=conversation)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    try:
        response = model.invoke(messages)
        raw = response.content if isinstance(response.content, str) else str(response.content)
        summary = raw.strip()
    except Exception:
        return ""

    if not summary:
        return ""

    # 摘要仍超长 → 硬裁剪
    if len(summary) > max_chars:
        # 按字符数硬裁剪消息列表
        return trim_to_char_budget(summary, max_chars, suffix="...（摘要已截断）")

    return summary


def apply_history_budget(
    all_messages: list[BaseMessage],
    history_budget: int,
    model: BaseChatModel | None = None,
) -> list[BaseMessage]:
    """在 history 字符预算内组装消息列表：旧消息摘要 + 最近原文。
    
    策略：
      1. 未超限 → 原样返回
      2. 超限 → 用 select_recent_messages_within_budget 保留最近原文
      3. 若有被丢弃的旧消息且够长 → LLM 摘要，前置一条 SystemMessage
      4. 摘要 + 最近原文仍超限 → 再次裁剪最近原文

    Args:
        all_messages: PG 转好的全量历史（升序）
        history_budget: history 区字符预算
        model: 可选 LLM；None 时只做选取、不做摘要

    Returns:
        裁剪后的消息列表
    """
    if not all_messages:
        return []

    # 1. 全量未超限，直接返回
    if messages_char_count(all_messages) <= history_budget:
        return all_messages

    # 2. 先保留最近原文（完整消息，不截断单条中间）
    recent = select_recent_messages_within_budget(all_messages, history_budget)
    dropped = all_messages[: len(all_messages) - len(recent)]

    # 3. 无丢弃 或 无 model → 只返回 recent
    if not dropped or not model:
        return recent

    # 4. 有丢弃 且 model 可用 → 调 LLM 摘要
    summary_budget = int(history_budget * HISTORY_SUMMARY_RATIO)    # 历史摘要在 history 预算里最多占用的比例
    summary_text = compress_history_with_llm(dropped, model, summary_budget)
    
    if not summary_text:
        return recent

    # 5. 用 SystemMessage 承载摘要，下游 synthesis 能识别为「背景」而非用户新提问
    summary_msg = SystemMessage(content=f"【此前对话摘要】\n{summary_text}")
    combined = [summary_msg] + recent

    # 6. 合并后仍超限 → 缩小 recent 区域
    if messages_char_count(combined) > history_budget:
        # 给摘要留出空间后，重新计算 recent 预算
        summary_len = messages_char_count([summary_msg])        # 查看摘要实际占了多少
        recent_budget = max(history_budget - summary_len, 200)  # 剩下的才是 recent 的大小
        recent = select_recent_messages_within_budget(all_messages, recent_budget)
        combined = [summary_msg] + recent

    return combined
    







def load_context(state: MainState, model: BaseChatModel | None = None) -> dict:
    """加载会话历史 + 用户画像，按 token 预算裁剪后写入 State。

    LangGraph 的第一个节点。阶段 7.2 升级：
      - 读上一轮 intent 决定预算模式（task 给工具结果留更多 room）
      - MEMORY.md 未超限原样注入；超限复用 truncate_memory（LLM 摘要，不写盘）
      - 历史超 budget 时 LLM 摘要旧消息 + 保留最近原文

    Args:
        state: MainState，至少含 session_id；可有上一轮 intent
        model: 可选 LLM，由 main_graph 的 load_context_node 注入 get_llm()

    Returns:
        dict: {StateField.HISTORY_MESSAGES: [...], StateField.MEMORY_CONTEXT: "..."}
    """
    session_id = state.get(StateField.SESSION_ID, "")

    # 1. 按上一轮 intent 分配三区预算（首轮无 intent → default）  history / memory / tool
    mode = normalize_budget_mode(state.get(StateField.INTENT))
    budget = get_context_budget(mode)

    # 2. 从 PG 拉历史，转 LangChain 类型
    all_pg = db_load_messages(session_id)         # list[dict]，按时间升序
    if len(all_pg) > MAX_HISTORY_FETCH:
        all_pg = all_pg[-MAX_HISTORY_FETCH:]
    all_lc = _pg_dicts_to_langchain(all_pg)

    # 3. history 区：预算裁剪 + 可选 LLM 摘要
    langchain_messages = apply_history_budget(
        all_lc,                                       # LangChain 消息列表
        history_budget=budget.history,                # history 区字符预算
        model=model,                                  # 可选 LLM，由 main_graph 的 load_context_node 注入 get_llm()
    )

    # 4. memory 区：读完整 MEMORY.md；仅当塞进本轮 prompt 超 budget 时才压缩
    #    复用 memory_update.truncate_memory（LLM 摘要 → 硬裁剪兜底），不修改磁盘文件
    memory_context = ""
    if os.path.exists(MEMORY_PATH):
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            memory_context = f.read()

    memory_context = truncate_memory(
        memory_context,
        max_chars=budget.memory,
        model=model,
    )

    # 5. 返回部分 State 更新 — LangGraph 自动 merge
    return {
        StateField.HISTORY_MESSAGES: langchain_messages,
        StateField.MEMORY_CONTEXT: memory_context,
    }
