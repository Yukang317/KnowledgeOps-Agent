"""
LLM 调用成本记录与每日熔断 — 阶段 8.0a

架构位置：
    agent/llm_setting.py 的 invoke_llm() 是全项目唯一的 LLM 调用入口。
    本模块挂在它旁边，做两件事：

      1. **记账**：每次调用后，把 token 数和折算出的人民币金额写进
         PostgreSQL 的 llm_usage 表。之后 /monitor 面板读这张表画成本曲线。

      2. **熔断**：每次调用前，先查今天已经花了多少钱。超过日预算就
         直接拒绝调用，抛 BudgetExceededError。这是防「prompt 写错导致
         死循环狂刷 API」的最后一道保险——作者是自费买的 DeepSeek 额度。

    数据流：
        invoke_llm() 调用前
          → check_daily_budget() 查 llm_usage 表今日累计
          → 超预算则抛 BudgetExceededError，调用根本不发出去
        invoke_llm() 调用后
          → extract_usage(response) 从 AIMessage 里抠出 token 数
          → estimate_cost() 按 DeepSeek 价目表折算成元
          → record_usage() 写一行进 llm_usage 表

⚠️ 为什么要自己记而不是只看 Langfuse：
    Langfuse（阶段 8.0b 接入）是看链路和调 prompt 用的，数据在别人云上，
    且免费层有保留期限。熔断必须依赖**本地、同步、可靠**的数据源，
    不能因为 Langfuse 挂了就失去成本保护。两者职责不重叠。

⚠️ DeepSeek 计费的特殊性：
    DeepSeek 有「缓存命中」折扣——重复的 prompt 前缀走缓存，价格低一个量级。
    响应里 usage 字段会区分 prompt_cache_hit_tokens 和 prompt_cache_miss_tokens。
    估算成本时要分开算，否则会高估好几倍。价目以官方文档为准，
    本模块的价格常量需要作者定期核对。

建表：本模块的 ensure_table() 负责，也可以合并进 db.py 的 init_db()。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from db import _get_conn

logger = logging.getLogger(__name__)

# ── 计费参数（单位：元 / 百万 token，需按官方价目表定期核对）──────────

# 输入 token 缓存未命中价
PRICE_INPUT_MISS: float = 2.0

# 输入 token 缓存命中价（便宜一个量级）
PRICE_INPUT_HIT: float = 0.2

# 输出 token 价
PRICE_OUTPUT: float = 8.0

# 每日预算上限（元）。阶段 8.0c 的验收标准是「月成本告警阈值 5 元」，
# 按 30 天摊到每天约 0.17 元，这里留一点余量
DAILY_BUDGET_YUAN: float = 0.5


class BudgetExceededError(RuntimeError):
    """当日 LLM 花费已超预算，拒绝继续调用。

    继承 RuntimeError 而不是 Exception，是为了让 llm_setting.py 里的
    `_is_retryable()` 天然判定为「不可重试」——重试只会更费钱。
    """


@dataclass
class UsageRecord:
    """一次 LLM 调用的用量快照。

    做成 dataclass 而不是裸 dict，是为了让 record_usage() 的调用方
    在写错字段名时立刻报错，而不是悄悄往表里写 NULL。

    Attributes:
        model: 模型名，如 "deepseek-chat"
        prompt_tokens: 输入 token 总数（命中 + 未命中）
        cache_hit_tokens: 其中命中缓存的部分，没有则为 0
        completion_tokens: 输出 token 数
        cost_yuan: 折算后的人民币金额
        session_id: 来源会话，便于按会话归因成本；后台任务可为 None
        node_name: 来源节点名（router / task_planner / ...），便于定位
                   「哪个节点最烧钱」，这是 8.5 成本面板的核心维度
    """

    model: str
    prompt_tokens: int
    cache_hit_tokens: int
    completion_tokens: int
    cost_yuan: float
    session_id: str | None = None
    node_name: str | None = None


def ensure_table() -> None:
    """创建 llm_usage 表（不存在时）。

    表结构设计要点：
      - created_at 必须建索引，因为 check_daily_budget() 每次调用前都要
        按日期范围聚合查询，没索引的话表一大就是全表扫描
      - cost_yuan 用 NUMERIC(12, 6) 而不是 float，钱不能用浮点存，
        累加会有精度误差
      - node_name 允许 NULL，因为早期调用点可能还没传

    参考 db.py 的写法：psycopg2 连接、with conn.cursor()、
    最后 conn.commit() + finally conn.close()。
    """
    # TODO(human): 用 db._get_conn() 拿连接，CREATE TABLE IF NOT EXISTS llm_usage
    #              (id SERIAL PK, model TEXT, prompt_tokens INT, cache_hit_tokens INT,
    #               completion_tokens INT, cost_yuan NUMERIC(12,6), session_id TEXT,
    #               node_name TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
    #              再建 created_at 索引


def extract_usage(response: Any) -> tuple[int, int, int]:
    """从 LLM 响应里抠出 token 用量。

    LangChain 的 AIMessage 把用量放在 `response.usage_metadata` 里
    （标准字段：input_tokens / output_tokens / total_tokens），
    但 DeepSeek 的缓存命中数只在原始响应 `response.response_metadata
    ["token_usage"]["prompt_cache_hit_tokens"]` 里，标准字段没有。
    所以两个地方都要取，且都要容错——不同 LangChain 版本字段会变，
    取不到就返回 0，**绝不能因为统计取不到而让主流程崩掉**。

    Args:
        response: invoke_llm() 的返回值，通常是 AIMessage。

    Returns:
        tuple: (prompt_tokens, cache_hit_tokens, completion_tokens)，
               任何一项取不到都用 0 填。
    """
    # TODO(human): 从 usage_metadata 取 input/output tokens，
    #              从 response_metadata["token_usage"] 取缓存命中数，全程用 getattr + .get 容错


def estimate_cost(
    prompt_tokens: int,
    cache_hit_tokens: int,
    completion_tokens: int,
) -> float:
    """按价目表把 token 数折算成人民币。

    计算方式：
        未命中输入 = prompt_tokens - cache_hit_tokens
        成本 = 未命中输入 × PRICE_INPUT_MISS / 1e6
             + cache_hit_tokens × PRICE_INPUT_HIT / 1e6
             + completion_tokens × PRICE_OUTPUT / 1e6

    注意 cache_hit_tokens 是**包含在** prompt_tokens 里的，不是额外的，
    所以要先减出未命中部分，否则输入会被重复计费一次。

    Args:
        prompt_tokens: 输入 token 总数
        cache_hit_tokens: 其中命中缓存的部分
        completion_tokens: 输出 token 数

    Returns:
        float: 人民币金额，保留 6 位小数。
    """
    # TODO(human): 先算出未命中输入 token 数（注意不要算成负数），再按三档价格加总


def record_usage(record: UsageRecord) -> None:
    """把一次调用的用量写进 llm_usage 表。

    这是**旁路统计**，不是主流程。任何异常都必须在这里吞掉并记 WARNING，
    绝不能让「记账失败」导致用户的对话失败——用户宁可少一条统计，
    也不愿意因为数据库抖了一下就看到报错页面。

    Args:
        record: 用量快照。
    """
    # TODO(human): try 里写 INSERT INTO llm_usage(...) VALUES(...)；
    #              except 里 logger.warning 后 return，不要往外抛


def today_cost() -> float:
    """查询今日累计花费（元）。

    SQL 用 `WHERE created_at >= CURRENT_DATE` 而不是
    `WHERE DATE(created_at) = CURRENT_DATE`——后者会让 created_at 上的
    索引失效（函数包裹了索引列），表一大就变全表扫描。

    Returns:
        float: 今日累计金额；表为空或查询失败时返回 0.0。
    """
    # TODO(human): SELECT COALESCE(SUM(cost_yuan), 0) FROM llm_usage
    #              WHERE created_at >= CURRENT_DATE；异常时返回 0.0


def check_daily_budget(budget: float = DAILY_BUDGET_YUAN) -> None:
    """调用 LLM 前的熔断检查，超预算直接抛异常。

    「查询失败时放行」是刻意的设计选择：如果 PG 挂了导致查不到今日花费，
    应该让对话继续跑（today_cost 返回 0.0 自然就放行了），而不是因为
    统计系统故障把整个助理停掉。代价是 PG 挂掉期间失去成本保护，
    这个风险比「助理完全不可用」小得多。

    Args:
        budget: 日预算上限（元），默认 DAILY_BUDGET_YUAN。

    Raises:
        BudgetExceededError: 今日累计已达或超过预算时。
    """
    # TODO(human): 调 today_cost()，>= budget 时 logger.error 后抛 BudgetExceededError


def usage_summary(days: int = 7) -> list[dict[str, Any]]:
    """按天汇总最近 N 天的用量，供 /monitor 成本面板画图。

    Args:
        days: 往前统计多少天，默认 7。

    Returns:
        list[dict]: 每天一条，形如
            [{"day": "2026-09-15", "calls": 42, "tokens": 15000, "cost": 0.031}, ...]
            按日期正序排列（图表从左到右是时间递增）。
    """
    # TODO(human): 按 DATE(created_at) 分组聚合 COUNT(*) / SUM(tokens) / SUM(cost)，
    #              限制在最近 days 天内，按日期正序返回
