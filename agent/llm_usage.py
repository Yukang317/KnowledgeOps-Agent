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

建表：本模块的 ensure_table() 负责（app.py 启动时 db.init_db() 之后调用）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass          # dataclass 装饰器：自动生成 __init__ / __repr__ 等
from typing import Any

from db import _get_conn  # 复用的 psycopg2 连接函数（#19 起从连接池借/还，池不可用时退回直连）

logger = logging.getLogger(__name__)  # 模块级 logger，记账失败 / 查询失败时打 WARNING

# ── 计费参数（单位：元 / 百万 token，需按官方价目表定期核对）──────────

# 输入 token 缓存未命中价：此刻值 2.0 元 / 100 万 token
PRICE_INPUT_MISS: float = 2.0

# 输入 token 缓存命中价（便宜一个量级）：此刻值 0.2 元 / 100 万 token
PRICE_INPUT_HIT: float = 0.2

# 输出 token 价：此刻值 8.0 元 / 100 万 token
PRICE_OUTPUT: float = 8.0

# 每日预算上限（元）：既告警又熔断（硬上限）。
# 为什么熔断放在「日」而不是「月」：要防的是 prompt 写错导致死循环在几十分钟内烧光额度，
# 日上限把单日最大损失卡在 2 元，第二天自动恢复。
# 此刻值：2.0 元（今天累计花费 >= 2.0 就记录 ERROR 并抛出 BudgetExceededError）
DAILY_BUDGET_YUAN: float = 2.0

# 每月预算告警阈值（元）：只告警、不拦截调用（日上限已在兜底）。
# 数值与日预算对齐：2.0 元/天 × 30 天 = 60 元。
# 此刻值：60.0 元（本月累计花费 >= 60.0 时写 WARNING 日志，/monitor 与健康检查标红）
MONTHLY_BUDGET_YUAN: float = 60.0


class BudgetExceededError(RuntimeError):
    """当日 LLM 花费已超预算，拒绝继续调用。

    继承 RuntimeError 而不是 Exception，是为了让 llm_setting.py 里的
    `_is_retryable()` 直接判定为「不可重试」（它只认那三种网络异常）——重试只会更费钱。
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

    model: str                     # 此刻值例："deepseek-chat"
    prompt_tokens: int             # 此刻值例：1000
    cache_hit_tokens: int          # 此刻值例：800
    completion_tokens: int         # 此刻值例：500
    cost_yuan: float               # 此刻值例：0.00456
    session_id: str | None = None  # 默认 None（调用点没传时）；有值时例："sess-123"
    node_name: str | None = None   # 默认 None；有值时例："router"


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
    # 这里是 psycopg2（和 db.py 一致），不是 checkpointer.py 用的 psycopg3 池
    conn = _get_conn()  # 新建一条 psycopg2 连接，连接参数来自 .env 的 PG_*
    try:
        with conn.cursor() as cur:  # cursor 是执行 SQL 的工具，with 结束自动 close
            # CREATE TABLE IF NOT EXISTS：表不存在才建；已存在时什么都不做（幂等）
            cur.execute("""
                CREATE TABLE IF NOT EXISTS llm_usage (
                    id                SERIAL PRIMARY KEY,             -- 自增主键：1, 2, 3...
                    model             TEXT NOT NULL,                  -- 模型名，例 "deepseek-chat"
                    prompt_tokens     INTEGER NOT NULL DEFAULT 0,     -- 输入 token 总数，例 1000
                    cache_hit_tokens  INTEGER NOT NULL DEFAULT 0,     -- 命中缓存数，例 800
                    completion_tokens INTEGER NOT NULL DEFAULT 0,     -- 输出 token 数，例 500
                    -- 钱不能用 float 存：二进制浮点表示不了 0.1 这类十进制小数，
                    -- 累加久了有误差；NUMERIC 是精确十进制
                    -- 此刻值范围例：0.004560
                    cost_yuan         NUMERIC(12, 6) NOT NULL DEFAULT 0,
                    -- 允许 NULL：改造分步做，早期调用点可能还没传这两个参数
                    session_id        TEXT,                           -- 会话 ID，例 "sess-123" 或 NULL
                    node_name         TEXT,                           -- 来源节点，例 "router" 或 NULL
                    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP  -- 不传时 PG 自动填当前时间，例 2026-12-24 15:30:12
                )
            """)
            # 熔断检查每次调用前都要按日期聚合，没有索引会变成全表扫描
            # 索引名 idx_llm_usage_created_at，建在 created_at 列的原始值上（B-tree 普通索引）
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_llm_usage_created_at
                ON llm_usage (created_at)
            """)
        conn.commit()  # 提交：把建表/建索引永久写入 PG（psycopg2 默认不自动提交）
    finally:
        # 建表失败时异常直接往外抛（启动时就要暴露问题），但连接一定要关，防止连接泄漏
        conn.close()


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
    # 第一处：LangChain 标准字段，跨模型统一，里面有输入/输出 token 总数
    # 此刻值例：response.usage_metadata == {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    # getattr(response, "usage_metadata", None)：属性不存在 → None；or {} 把 None 兜成空字典
    meta = getattr(response, "usage_metadata", None) or {}
    if not isinstance(meta, dict):  # 万一字段不是 dict（例如字符串），当空字典处理，避免后面 .get() 报错
        meta = {}
    prompt_tokens = int(meta.get("input_tokens", 0) or 0)        # 此刻值例：1000
    completion_tokens = int(meta.get("output_tokens", 0) or 0)   # 此刻值例：500

    # 第二处：DeepSeek 原始响应，缓存命中数只有这里有，标准字段没有对应项
    # 此刻值例：response.response_metadata == {"token_usage": {"prompt_cache_hit_tokens": 800, ...}}
    raw = getattr(response, "response_metadata", None) or {}  # 属性不存在 / 值是 None → 空字典
    if not isinstance(raw, dict):
        raw = {}
    token_usage = raw.get("token_usage", {}) or {}  # 取原始响应里的 token_usage 子字典，此刻值例：{"prompt_cache_hit_tokens": 800}
    if not isinstance(token_usage, dict):
        token_usage = {}
    cache_hit = int(token_usage.get("prompt_cache_hit_tokens", 0) or 0)  # 此刻值例：800

    # 兜底：某些 LangChain 版本不填 usage_metadata，从原始响应补
    if prompt_tokens == 0:      # 标准字段没取到输入 token → 用原始响应的 prompt_tokens
        prompt_tokens = int(token_usage.get("prompt_tokens", 0) or 0)  # 此刻值例：300
    if completion_tokens == 0:  # 标准字段没取到输出 token → 用原始响应的 completion_tokens
        completion_tokens = int(token_usage.get("completion_tokens", 0) or 0)  # 此刻值例：100

    # 返回三元组顺序固定：(输入总数, 缓存命中数, 输出数)
    # 此刻值例：(1000, 800, 500)；如果传进来的是空对象则返回 (0, 0, 0)
    return prompt_tokens, cache_hit, completion_tokens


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
        cache_hit_tokens: token 总数中命中缓存的部分
        completion_tokens: 输出 token 数

    Returns:
        float: 人民币金额，保留 6 位小数。
    """
    # 先用 min 把命中数夹到不超过总数（防上游给的脏数据 hit > prompt），再用 max 防止 miss 算成负数
    # 此刻值示例：prompt_tokens=1000、cache_hit_tokens=800 → hit=800、miss=200
    hit = max(0, min(cache_hit_tokens, prompt_tokens))  # 此刻值：800（命中缓存的输入 token 数）
    miss = max(0, prompt_tokens - hit)                  # 此刻值：200（未命中缓存的输入 token 数）

    # 三档分别计价再相加：三个价格常量的单位都是「元 / 百万 token」，所以最后统一除以 1_000_000
    # 此刻值示例：(200×2.0 + 800×0.2 + 500×8.0) / 1_000_000 = 4560 / 1e6 = 0.00456
    cost = (
        miss * PRICE_INPUT_MISS        # 未命中输入：200 × 2.0 = 400
        + hit * PRICE_INPUT_HIT        # 命中输入：800 × 0.2 = 160
        + completion_tokens * PRICE_OUTPUT  # 输出：500 × 8.0 = 4000
    ) / 1_000_000  # 下划线是数字分隔符，和写 1000000 完全等价，只为好读

    # 保留 6 位小数，和数据库列 cost_yuan NUMERIC(12,6) 的精度对齐
    # 此刻返回值：0.00456（即验收里写的 0.004560）
    return round(cost, 6)


def record_usage(record: UsageRecord) -> None:
    """把一次调用的用量写进 llm_usage 表。

    这是**旁路统计**，不是主流程。任何异常都必须在这里吞掉并记 WARNING，
    绝不能让「记账失败」导致用户的对话失败——用户宁可少一条统计，
    也不愿意因为数据库抖了一下就看到报错页面。

    Args:
        record: 用量快照。
    """
    # 外层 try 要把 _get_conn() 也包进去：数据库连不上时异常是在取连接那一行抛的
    try:
        conn = _get_conn()  # 此刻值例：新建立的 psycopg2 连接；PG 挂了这里直接抛异常，被外层 except 接住
        try:
            with conn.cursor() as cur:  # 执行 SQL 的游标，with 结束自动关闭
                # 一律用 %s 占位符交给 psycopg2 转义，绝不用 f-string 拼 SQL（防注入 + 免引号转义出错）
                cur.execute(
                    """
                    INSERT INTO llm_usage
                        (model, prompt_tokens, cache_hit_tokens,
                         completion_tokens, cost_yuan, session_id, node_name)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.model,             # 此刻值例："deepseek-chat"
                        record.prompt_tokens,     # 此刻值例：1000
                        record.cache_hit_tokens,  # 此刻值例：800
                        record.completion_tokens, # 此刻值例：500
                        record.cost_yuan,         # 此刻值例：0.00456
                        record.session_id,        # 此刻值例："sess-123" 或 None
                        record.node_name,         # 此刻值例："router" 或 None
                    ),
                )
            conn.commit()  # 提交：这一行才真正写进 PG（psycopg2 默认不自动提交）
        finally:
            conn.close()  # 无论 INSERT 成功失败都关闭连接
    except Exception as exc:
        # 旁路统计：记账失败只记 WARNING，绝不能让用户对话跟着失败
        # 此刻值例：logger.warning("llm_usage 记账失败（已忽略）: %s", exc)
        logger.warning("llm_usage 记账失败（已忽略）: %s", exc)


def today_cost() -> float:
    """查询今日累计花费（元）。

    SQL 用 `WHERE created_at >= CURRENT_DATE` 而不是
    `WHERE DATE(created_at) = CURRENT_DATE`——后者会让 created_at 上的
    索引失效（函数包裹了索引列），表一大就变全表扫描。

    Returns:
        float: 今日累计金额；表为空或查询失败时返回 0.0。
    """
    try:
        conn = _get_conn()  # 新建 psycopg2 连接；连不上会抛异常，被外层 except 接住
        try:
            with conn.cursor() as cur:
                # 用 created_at >= CURRENT_DATE 而非 DATE(created_at) = CURRENT_DATE：
                # 后者在索引列外面套了函数，created_at 上的索引会失效
                # COALESCE 兜底：表为空时 SUM 返回 NULL，float(None) 会抛 TypeError
                # 此刻 SQL 效果：假设表里有今天两条记录 0.00456 和 0.01234 → SUM = 0.01690
                cur.execute(
                    "SELECT COALESCE(SUM(cost_yuan), 0) FROM llm_usage "
                    "WHERE created_at >= CURRENT_DATE"
                )
                return float(cur.fetchone()[0])  # fetchone() 返回一行 (Decimal('0.016900'),)；[0] 取第一列再转 float
        finally:
            conn.close()  # 查询结束（成功或异常）都关闭连接
    except Exception as exc:
        # 刻意放行（熔断的取舍）：PG 挂了查不到花费时按 0 处理，
        # 宁可暂时失去成本保护，也不让整个助理因为统计故障停摆
        logger.warning("查询今日花费失败，按 0 处理: %s", exc)
        return 0.0  # 此刻返回值：0.0（上层 check_daily_budget 看到 0.0 会放行）


def month_cost() -> float:
    """查询本月累计花费（元）。

    SQL 用 `created_at >= date_trunc('month', CURRENT_DATE)`：
    date_trunc 只作用在右侧 CURRENT_DATE 常量上，左侧 created_at 保持裸列，
    因此创建在 created_at 上的索引仍能使用。

    Returns:
        float: 本月 1 日至今累计金额；表为空或查询失败时返回 0.0。
    """
    try:
        conn = _get_conn()  # 新建/借出 psycopg2 连接；连不上会抛异常，被外层 except 接住
        try:
            with conn.cursor() as cur:
                # date_trunc('month', CURRENT_DATE)：把今天截断到本月 1 日 00:00:00
                # 此刻 SQL 效果（今天 2026-12-30）：统计 created_at >= 2026-12-01 00:00:00 的全部花费
                # COALESCE 兜底：本月没有记录时 SUM 返回 NULL，转 float 会抛 TypeError
                cur.execute(
                    "SELECT COALESCE(SUM(cost_yuan), 0) FROM llm_usage "
                    "WHERE created_at >= date_trunc('month', CURRENT_DATE)"
                )
                return float(cur.fetchone()[0])  # 此刻返回值例：0.0（本月还没调用）或 12.3456
        finally:
            conn.close()  # 查询结束（成功或异常）都关闭/归还连接
    except Exception as exc:
        # 与 today_cost 一致的取舍：统计库故障时按 0 处理，不让告警本身拖垮主流程
        logger.warning("查询本月花费失败，按 0 处理: %s", exc)
        return 0.0  # 此刻返回值：0.0


def budget_status() -> dict[str, Any]:
    """返回今日/本月成本与预算状态，供 /monitor 面板、健康检查和日志共用。

    每次都实时查两次 PG（today_cost + month_cost）；在 PG 故障时两者都返回 0.0，
    不会抛异常。

    Returns:
        dict: 此刻返回值示例（正常情况）：
            {
              "today_cost": 0.12,          # 今日已花 0.12 元
              "daily_budget": 2.0,         # 日预算 2.0 元
              "daily_exceeded": False,     # 今日未超限
              "month_cost": 3.4,           # 本月已花 3.4 元
              "monthly_budget": 60.0,      # 月告警阈值 60.0 元
              "monthly_exceeded": False,   # 本月未超限
            }
    """
    # 此刻值例：today_cost()=0.12、month_cost()=3.4
    today = today_cost()
    month = month_cost()
    # 返回扁平 dict：前端直接 JSON 序列化，不需要再嵌套解析
    return {
        "today_cost": today,                             # 此刻值例：0.12
        "daily_budget": DAILY_BUDGET_YUAN,               # 此刻值：2.0
        "daily_exceeded": today >= DAILY_BUDGET_YUAN,    # 此刻值例：0.12 >= 2.0 → False
        "month_cost": month,                             # 此刻值例：3.4
        "monthly_budget": MONTHLY_BUDGET_YUAN,           # 此刻值：60.0
        "monthly_exceeded": month >= MONTHLY_BUDGET_YUAN,  # 此刻值例：3.4 >= 60.0 → False
    }


def check_daily_budget(
    budget: float = DAILY_BUDGET_YUAN,
    monthly_budget: float = MONTHLY_BUDGET_YUAN,
) -> None:
    """调用 LLM 前的熔断检查：日超限抛异常，月超限只告警。

    「查询失败时放行」是刻意的设计选择：如果 PG 挂了导致查不到今日花费，
    应该让对话继续跑（today_cost 返回 0.0 自然就放行了），而不是因为
    统计系统故障把整个助理停掉。代价是 PG 挂掉期间失去成本保护，
    这个风险比「助理完全不可用」小得多。

    Args:
        budget: 日预算上限（元），默认 DAILY_BUDGET_YUAN（此刻值 2.0）。
        monthly_budget: 月告警阈值（元），默认 MONTHLY_BUDGET_YUAN（此刻值 60.0）。

    Raises:
        BudgetExceededError: 今日累计已达或超过日预算时。
    """
    # today_cost() 查 PG 里今天所有记录的 cost_yuan 之和。
    # 它内部吞异常：PG 挂了会返回 0.0，所以这里自然就放行（刻意取舍）
    # 此刻值示例：今天已花 2.123 元 → spent=2.123
    spent = today_cost()

    # 达到或超过日预算就拒绝：默认 budget=DAILY_BUDGET_YUAN=2.0 元
    # 此刻值比较：2.123 >= 2.0 → True（触发熔断）
    if spent >= budget:
        # 先记 ERROR 日志，运维在日志里能看到熔断是什么时候触发的
        # %.4f / %.2f 是格式化占位：保留 4 位 / 2 位小数
        logger.error(
            "今日 LLM 花费 %.4f 元已达预算上限 %.2f 元，触发熔断", spent, budget
        )

        # 抛 BudgetExceededError（文件顶部的 class，继承 RuntimeError）。
        # 它不在 llm_setting._is_retryable 白名单里 → 不会被自动重试，只抛一次
        raise BudgetExceededError(
            f"今日 AI 调用额度已用完（{spent:.4f}/{budget:.2f} 元），请明天再试"
        )

    # 日预算没超，再查本月累计：月超限只写 WARNING 告警，不阻断本次调用。
    # 此刻值示例：本月已花 60.5 元 → 60.5 >= 60.0 → 记录一条 WARNING 后继续调用
    monthly_spent = month_cost()
    if monthly_spent >= monthly_budget:
        logger.warning(
            "本月 LLM 花费 %.4f 元已达告警阈值 %.2f 元（仅告警，不熔断）",
            monthly_spent,
            monthly_budget,
        )


def usage_summary(days: int = 7) -> list[dict[str, Any]]:
    """按天汇总最近 N 天的用量，供 /monitor 成本面板画图。

    Args:
        days: 往前统计多少天，默认 7。

    Returns:
        list[dict]: 每天一条，形如
            [{"day": "2026-09-15", "calls": 42, "tokens": 15000, "cost": 0.031}, ...]
            按日期正序排列（图表从左到右是时间递增）。
    """
    try:
        conn = _get_conn()  # 新建 psycopg2 连接；连不上抛异常，被外层 except 接住
        try:
            with conn.cursor() as cur:
                # make_interval(days => %s) 是 PG 函数写法，比拼 "'7 days'::interval"
                # 字符串安全（days 作为参数传入，不拼进 SQL 文本）；
                # 输入+输出 token 一起汇总成该天总 token 用量
                # GROUP BY day：同一天的多条记录合成一行；ORDER BY day：按日期从早到晚
                # 此刻 SQL 效果：days=7 时算「今天往前 7 天」的范围
                cur.execute(
                    """
                    SELECT DATE(created_at)                       AS day,     -- 日期，例 2026-12-24
                           COUNT(*)                               AS calls,   -- 当天调用次数，例 42
                           SUM(prompt_tokens + completion_tokens) AS tokens,  -- 当天总 token，例 15000
                           SUM(cost_yuan)                         AS cost     -- 当天总花费，例 0.031
                    FROM llm_usage
                    WHERE created_at >= CURRENT_DATE - make_interval(days => %s)
                    GROUP BY day
                    ORDER BY day
                    """,
                    (days,),  # 参数化传入 days（默认 7）；%s 会被替换成 7 并安全转义
                )
                rows = cur.fetchall()  # 此刻值例：[(date(2026,12,23), 2, 15000, Decimal('0.031')), (date(2026,12,24), 1, 100, Decimal('0.0001'))]

            # NUMERIC 列 psycopg2 读出来是 Decimal，json.dumps 不认识，
            # 必须在这里转成 float/int，否则 FastAPI 返回时会序列化失败
            return [
                {
                    "day": str(row[0]),         # 此刻值例："2026-12-23"（date 转字符串）
                    "calls": int(row[1]),       # 此刻值例：2
                    "tokens": int(row[2] or 0), # 此刻值例：15000；SUM 为 NULL 时兜底 0
                    "cost": float(row[3] or 0), # 此刻值例：0.031（Decimal → float）；NULL 兜底 0
                }
                for row in rows
            ]
        finally:
            conn.close()  # 查询结束（成功或异常）都关闭连接
    except Exception as exc:
        # 面板数据源故障时返回空列表，让 /monitor 页面至少其他部分还能打开
        logger.warning("用量汇总查询失败: %s", exc)
        return []  # 此刻返回值：[]（没有汇总数据）
