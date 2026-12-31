"""
任务规划 — Phase 1 规划节点

职责：
  用户复杂任务 → LLM 分解为有序步骤(JSON) → 写入 State.plan

数据流位置：
  intent_route(task) → 【本节点】 → task_step_executor
"""

from langchain_core.runnables import RunnableConfig
import json
import logging
import time
from typing import Any

from langchain_core.language_models import BaseChatModel

from agent.state import MainState, StateField
from agent.tools.registry import list_tools
from agent.trace import trace_plan_created
from agent.llm_setting import get_llm, invoke_llm   # 统一入口：单例 + 30s 超时 + 指数退避重试

logger = logging.getLogger(__name__)

# ── 常量 ──────────────────────────────────────────────────────

# Phase 1： 最多 5 步，防止 LLM 拆太细导致 token/API 成本失控
DEFAULT_MAX_PLAN_STEPS = 5

# 规划 prompt： 要求 LLM 输出 JSON steps 数组
PLANNER_PROMPT = """你是一位**任务规划师**（Task Planner）——擅长把用户的复杂需求拆成可逐步执行的有序步骤。

## 用户画像（辅助理解背景与偏好）
{memory_context}

## 可用工具（每步最多选一个；纯汇总步骤 tool 填 null）
{available_tools}

## 规划规则
1. 步骤必须**有序**，后一步可以依赖前一步的结果
2. 每步只做一件事，描述 15~40 字
3. 检索类步骤：tool 选 rag_search（个人知识库）/ exa_search（外网语义）/ tavily_search（实时事实）
4. 最后一步通常是 tool=null 的「汇总/交付」步骤，input 说明汇总要求
5. 总步骤数不超过 {max_steps} 步
6. 每步必须写 purpose（15~30 字）：这一步要拿到什么信息、为什么需要它（如「查本项目自己的设计」/「搜外网行业做法做对比」）。后续重规划会用它判断这一步是否仍必要

## 输出格式（严格 JSON，不要其他文字）
{{
    "steps": [
        {{
        "step_id": 1,
        "description": "步骤简述",
        "purpose": "这一步要拿到什么、为什么需要",
        "tool": "rag_search 或 exa_search 或 tavily_search 或 null",
        "input": "传给该步骤的查询/指令文本"
        }}
    ]
}}

## 用户任务
{question}
"""


# ── 1. JSON 解析（容错，模式同 inspire_diverge._parse_queries_json）──

def _normalize_step(raw_step: Any, fallback_index: int) -> dict | None:
    """把 LLM 返回的单条 step dict 清洗成标准格式。

    Args:
        raw_step: steps 列表的单个元素
        fallback_index: raw_step 在列表里排第几个（ step_id 的补充）

    Returns:
        标准 step dict，或 None（无效条目）
    """
    # 1. 类型检查
    if not isinstance(raw_step, dict):
        return None

    # 2. 提取核心字段
    description = str(raw_step.get("description", "")).strip()
    step_input = str(raw_step.get("input", "")).strip()
    if not description and not step_input:
        return None
    
    # 2.5 purpose：这一步的目的（给之后 replan 理解计划用）；LLM 没给就补空串（兼容旧输出）
    purpose = str(raw_step.get("purpose", "")).strip()

    # 3. tool 可能是 null / "null" / 空字符串 → 统一成 None
    tool_raw = raw_step.get("tool")
    if tool_raw is None or str(tool_raw).strip().lower() in ("", "null", "none"):
        tool_name = None
    else: 
        tool_name = str(tool_raw).strip()

    # 4. step_id 可能不是 int 类型，或者没返回这个字段，此时用 fallback_index 代替
    step_id = raw_step.get("step_id", fallback_index)
    try:
        step_id = int(step_id)
    except (TypeError, ValueError):
        step_id = fallback_index

    # 5. 字段相互兜底
    return {
        "step_id": step_id,
        "description": description or step_input[:40],      # 给人看的步骤简述
        "purpose": purpose,                                 # 这一步要拿到什么/为什么需要
        "tool": tool_name,
        "input": step_input or description,                 # 传给工具的查询参数
    }

def _parse_plan_json(
    raw: str,
    fallback_question: str,
    max_steps: int,
) -> list[dict]:
    """解析 LLM 返回的规划 JSON，失败时生成单步兜底 plan。

    Args:
        raw: LLM 原始输出（可能含 ```json 包裹）
        fallback_question: 解析失败时的兜底 input
        max_steps: 最多保留几步

    Returns:
        步骤 dict 列表，长度 1~max_steps 之间
    """
    text = raw.strip()

    # 1. 剥掉可能的 markdown 代码块
    if text.startswith("```"):
        lines = [
            line for line in text.split("\n")
            if not line.strip().startswith("```")
        ]
        text = "\n".join(lines).strip()

    # 2. 尝试解析 JSON
    try:
        # text = '{"steps": [{"step_id": 1, "description": "搜索RAG论文", "tool": 
        # "exa_search", "input": "RAG latest papers"}, {"step_id": 2, "description": 
        # "汇总报告", "tool": null, "input": "整理成报告"}]}'
        data = json.loads(text)
        # data 现在是：
        # {
        #     "steps": [
        #         {"step_id": 1, "description": "搜索RAG论文", "tool": "exa_search", 
        #         "input": "RAG latest papers"},
        #         {"step_id": 2, "description": "汇总报告", "tool": None, "input": 
        #         "整理成报告"}
        #     ]
        # }
        steps_raw = data.get("steps", [])
        # steps_raw 现在是：
        # [
        #     {"step_id": 1, "description": "搜索RAG论文", "tool": "exa_search", 
        #     "input": "RAG latest papers"},
        #     {"step_id": 2, "description": "汇总报告", "tool": None, "input": 
        #     "整理成报告"}
        # ]
        if not isinstance(steps_raw, list):
            raise ValueError("steps 不是列表")

        # 逐条清洗，用 enumerate 的序号当 fallback_index
        cleaned: list[dict] = []
        for i, item in enumerate(steps_raw, start=1):
            step = _normalize_step(item, fallback_index=i)
            if step:
                cleaned.append(step)
        
        # 解析成功且有有效步骤 -> 截断后强制重编号 1..N （不信 LLM 给的 id）
        if cleaned:
            cleaned = cleaned[:max_steps]
            for i, step in enumerate(cleaned, start=1):
                step["step_id"] = i
            return cleaned
    
    except (json.JSONDecodeError, ValueError, AttributeError) as e:
        logger.warning(f"规划 JSON 解析失败，使用兜底 plan: %s", e)

    # 3. 兜底：单步兜底 plan
    return [
        {
            "step_id": 1,
            "description": fallback_question[:40],    # 给人看的步骤简述
            "tool": "rag_search",                     # 兜底用个人知识库
            "input": fallback_question,               # 兜底用原始问题
        }
    ]

# ── 2. LLM 生成规划步骤 ──────────────────────────────────────

def generate_plan_steps(
    question: str,
    memory_context: str,
    model: BaseChatModel,
    max_steps: int = DEFAULT_MAX_PLAN_STEPS
) -> list[dict]:
    """调用 LLM 把用户任务分解为有序步骤列表。

    Args:
        question: 用户原始任务描述
        memory_context: MEMORY.md 内容，帮助 LLM 理解用户背景
        model: LangChain ChatModel 实例
        max_steps: 最多几步

    Returns:
        步骤 dict 列表
    """
    # 从注册表组装可用工具列表，list_tools() 只返回 func 不为 None 的工具，即真正能调用的
    tools = list_tools()
    tools_str = "\n".join(
        f"- {t['name']}: {t['description']}" for t in tools
    ) if tools else "（当前无可用工具）"

    # 组装 Prompt
    prompt = PLANNER_PROMPT.format(
        question=question,
        memory_context=memory_context.strip() or "（暂无）",
        available_tools=tools_str,
        max_steps=max_steps,
    )

    # 调用 LLM 生成步骤
    try:
        response = invoke_llm(prompt, model=model)
        raw = response.content if hasattr(response, "content") else str(response)
        raw = raw if isinstance(raw, str) else str(raw)
    
    except Exception as e:
        logger.error(f"生成规划步骤失败: %s", e)
        # 兜底的情况下就把用户的原话丢进知识库搜一下
        return _parse_plan_json("", fallback_question=question, max_steps=max_steps)
    
    # 解析 JSON
    return _parse_plan_json(raw, fallback_question=question, max_steps=max_steps)


# ── 3. LangGraph 节点入口 ──────────────────────────────────────

def task_planner(state: MainState, config: RunnableConfig | None = None) -> dict:
    """任务规划节点：LLM 拆步骤 → 初始化 plan / current_step / step_results。

    LangGraph 节点签名统一为 (state, config) -> dict；LLM 从 get_llm() 单例取。

    读取: user_question, memory_context, session_id, trace_id, max_plan_steps
    写入: plan, current_step=0, step_results=[]

    Args:
        state: 当前 MainState
        config: LangGraph 传入的运行配置（本节点不使用）

    Returns:
        dict: State 更新字段
    """
    question = state.get(StateField.USER_QUESTION, "")
    memory_context = state.get(StateField.MEMORY_CONTEXT, "")
    session_id = state.get(StateField.SESSION_ID, "")
    trace_id = state.get(StateField.TRACE_ID, "")
    max_steps = state.get(StateField.MAX_PLAN_STEPS, DEFAULT_MAX_PLAN_STEPS)
    model = get_llm()      # 进程内 LLM 单例（测试时 patch 本模块 get_llm）

    t0 = time.monotonic()

    # ① LLM 生成有序步骤
    plan = generate_plan_steps(
        question=question,
        memory_context=memory_context,
        model=model,
        max_steps=max_steps,
    )

    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # ② H2 追踪打点（步骤摘要，避免 JSONL 过大）
    if trace_id:
        preview = [f"{s['step_id']}.{s['description'][:30]}" for s in plan]
        trace_plan_created(
            trace_id,
            session_id,
            step_count=len(plan),
            steps_preview=preview,
            latency_ms=elapsed_ms,
        )

    # ③ 返回 State 更新 — current_step 从 0 开始，step_executor 取 plan[0]
    return {
        StateField.PLAN: plan,
        StateField.CURRENT_STEP: 0,
        StateField.STEP_RESULTS: [],
        # 同一 session 走 PG 检查点会带入上一轮的停止原因，每轮必须清空（否则路由键误判）
        StateField.PLAN_STOP_REASON: "",
    }