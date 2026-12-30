"""
阶段 8.1 #19 成本预算与健康检查测试 — 纯 mock、不连真实 PG、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/cost_budget_test.py

覆盖：
  1. 预算常量：日 2.0 元（告警+熔断）、月 60.0 元（仅告警）
  2. month_cost：date_trunc('month', CURRENT_DATE) 索引友好 SQL、Decimal→float、失败返回 0.0
  3. budget_status：返回今日/本月花费与是否超限，边界值 >= 判定
  4. check_daily_budget：日 >= 2.0 抛 BudgetExceededError；日 < 2.0 且月 >= 60 只写 WARNING 不抛
  5. health.check_llm_budget：正常 ok=True、月超限 ok=False、日超限 ok=False、异常兜底
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import patch

import agent.health as health
import agent.llm_usage as lu
from agent.llm_usage import (
    DAILY_BUDGET_YUAN,
    MONTHLY_BUDGET_YUAN,
    BudgetExceededError,
    budget_status,
    check_daily_budget,
    month_cost,
)

passed = 0
failed = 0


def check(name, actual, expected):
    """断言辅助：actual == expected 记 1 通过，否则记 1 失败并打印期望/实际。"""
    global passed, failed
    if actual == expected:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}\n     期望: {expected}\n     实际: {actual}")


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        if self.conn.execute_exc:
            raise self.conn.execute_exc
        self.conn.executed.append((sql, params))

    def fetchone(self):
        if self.conn.fetchone_exc:
            raise self.conn.fetchone_exc
        return (self.conn.fetchone_value,)


class FakeConn:
    def __init__(self):
        self.executed = []
        self.commits = 0
        self.closes = 0
        self.execute_exc = None
        self.fetchone_exc = None
        self.fetchone_value = None

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closes += 1


print("── 1. 预算常量 ──")
check("日预算 2.0 元", DAILY_BUDGET_YUAN, 2.0)
check("月告警阈值 60.0 元", MONTHLY_BUDGET_YUAN, 60.0)

print("\n── 2. month_cost ──")
conn = FakeConn()
conn.fetchone_value = Decimal("12.3456")
with patch.object(lu, "_get_conn", return_value=conn):
    cost = month_cost()
check("Decimal 转 float", cost, 12.3456)
sql, params = conn.executed[0]
check("SQL 用 date_trunc('month', CURRENT_DATE)", "date_trunc('month', CURRENT_DATE)" in sql, True)
check("SQL 不用 DATE(created_at)（避免索引失效）", "DATE(created_at)" not in sql, True)
check("SQL 含 COALESCE(SUM", "COALESCE(SUM(cost_yuan), 0)" in sql, True)
check("关闭连接", conn.closes, 1)

with patch.object(lu, "_get_conn", side_effect=RuntimeError("pg down")):
    check("连库失败返回 0.0", month_cost(), 0.0)

conn = FakeConn()
conn.fetchone_exc = RuntimeError("query failed")
with patch.object(lu, "_get_conn", return_value=conn):
    check("查询失败返回 0.0", month_cost(), 0.0)
    check("查询失败仍关闭连接", conn.closes, 1)

print("\n── 3. budget_status ──")
with patch.object(lu, "today_cost", return_value=0.12), \
     patch.object(lu, "month_cost", return_value=3.4):
    st = budget_status()
check("today_cost 透出", st["today_cost"], 0.12)
check("daily_budget=2.0", st["daily_budget"], 2.0)
check("daily_exceeded=False", st["daily_exceeded"], False)
check("month_cost 透出", st["month_cost"], 3.4)
check("monthly_budget=60.0", st["monthly_budget"], 60.0)
check("monthly_exceeded=False", st["monthly_exceeded"], False)

with patch.object(lu, "today_cost", return_value=2.0), \
     patch.object(lu, "month_cost", return_value=60.0):
    st = budget_status()
check("日花费恰为 2.0 → daily_exceeded=True（>=）", st["daily_exceeded"], True)
check("月花费恰为 60.0 → monthly_exceeded=True（>=）", st["monthly_exceeded"], True)

print("\n── 4. check_daily_budget ──")
with patch.object(lu, "today_cost", return_value=2.0), \
     patch.object(lu, "month_cost", return_value=2.0):
    raised = False
    try:
        check_daily_budget()
    except BudgetExceededError:
        raised = True
check("日花费 2.0 触发熔断抛 BudgetExceededError", raised, True)

with patch.object(lu, "today_cost", return_value=1.99), \
     patch.object(lu, "month_cost", return_value=2.0):
    raised = False
    try:
        check_daily_budget()
    except BudgetExceededError:
        raised = True
check("日花费 1.99 未超限不抛", raised, False)

# 月超限只告警不拦截：用 logger.warning 的 mock 断言确实打了 WARNING
with patch.object(lu, "today_cost", return_value=0.5), \
     patch.object(lu, "month_cost", return_value=60.0), \
     patch.object(lu.logger, "warning") as warn_mock:
    raised = False
    try:
        check_daily_budget()
    except BudgetExceededError:
        raised = True
check("月花费 60.0 不抛异常（仅告警）", raised, False)
check("月花费 60.0 打了 WARNING 日志", warn_mock.called, True)
check("WARNING 文案带告警阈值", "告警阈值" in warn_mock.call_args[0][0], True)

with patch.object(lu, "today_cost", return_value=0.5), \
     patch.object(lu, "month_cost", return_value=59.99), \
     patch.object(lu.logger, "warning") as warn_mock:
    check_daily_budget()
check("月花费 59.99 不打 WARNING", warn_mock.called, False)

print("\n── 5. health.check_llm_budget ──")
with patch.object(lu, "today_cost", return_value=0.12), \
     patch.object(lu, "month_cost", return_value=3.4):
    res = health.check_llm_budget()
check("正常 ok=True", res["ok"], True)
check("message 带今日金额", "0.12/2.00" in res["message"], True)
check("message 带本月金额", "3.40/60.00" in res["message"], True)
check("today_cost 透出", res["today_cost"], 0.12)
check("month_cost 透出", res["month_cost"], 3.4)

with patch.object(lu, "today_cost", return_value=0.5), \
     patch.object(lu, "month_cost", return_value=60.5):
    res = health.check_llm_budget()
check("月超限 ok=False", res["ok"], False)
check("message 标明月告警阈值已超", "月告警阈值已超" in res["message"], True)

with patch.object(lu, "today_cost", return_value=2.5), \
     patch.object(lu, "month_cost", return_value=2.5):
    res = health.check_llm_budget()
check("日超限 ok=False", res["ok"], False)
check("message 标明日预算已熔断", "日预算已熔断" in res["message"], True)

with patch.object(lu, "budget_status", side_effect=RuntimeError("boom")):
    res = health.check_llm_budget()
check("异常兜底 ok=False", res["ok"], False)
check("异常信息进 message", res["message"], "boom")

check("CHECKS 注册了 llm_budget", "llm_budget" in health.CHECKS, True)
check("CHECKS['llm_budget'] 指向 check_llm_budget", health.CHECKS["llm_budget"] is health.check_llm_budget, True)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
