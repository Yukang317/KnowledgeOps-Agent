"""
阶段 8.0a LLM 成本记账测试（AI 60% 部分）— 纯 mock、不连真实 PG、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/llm_usage_test.py

覆盖：
  1. ensure_table：建表 SQL（NUMERIC(12,6)）、created_at 索引、commit + close
  2. extract_usage：标准字段 + DeepSeek 缓存命中字段 + 缺失字段容错 + 原始响应回退
  3. record_usage：正常写入参数、连库失败吞异常、写入失败吞异常且关连接
  4. today_cost：索引友好 SQL（created_at >= CURRENT_DATE）、Decimal 转 float、失败返回 0.0
  5. usage_summary：Decimal/int 转换、按天正序 SQL、失败返回 []

注意：estimate_cost / check_daily_budget 是用户动手的核心 40%，骨架里还是
TODO(human)，本文件不测这两个（用户写完后另补验收）。
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

from agent import llm_usage as lu
from agent.llm_usage import (
    UsageRecord,
    ensure_table,
    extract_usage,
    record_usage,
    today_cost,
    usage_summary,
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
    """假游标：模拟 psycopg2 的 cursor，不连 PG；记录执行过的 SQL，返回预设的查询结果。"""

    def __init__(self, conn):
        self.conn = conn  # 指回所属的假连接，execute/fetch 都读写 conn 上预置的状态

    def __enter__(self):
        return self  # 让 `with conn.cursor() as cur:` 的 cur 就是当前 FakeCursor 对象

    def __exit__(self, exc_type, exc, tb):
        return False  # 不吞异常：with 块里抛错会继续往外传

    def execute(self, sql, params=None):
        if self.conn.execute_exc:
            raise self.conn.execute_exc  # 模拟 SQL 执行失败（例如测试吞异常分支）
        # 记录本次 SQL 与参数，此刻值例：[("INSERT INTO llm_usage ...", ("deepseek-chat", 1000, ...))]
        self.conn.executed.append((sql, params))

    def fetchone(self):
        if self.conn.fetchone_exc:
            raise self.conn.fetchone_exc  # 模拟查询失败
        # 返回一行 tuple；today_cost 里取 [0]。此刻值例：fetchone_value=Decimal("0.004560") → (Decimal("0.004560"),)
        return (self.conn.fetchone_value,)

    def fetchall(self):
        if self.conn.fetchall_exc:
            raise self.conn.fetchall_exc  # 模拟查询失败
        return self.conn.fetchall_value  # usage_summary 用；此刻值例：[(date(2026,12,23), 2, 15000, Decimal("0.031"))]


class FakeConn:
    """假连接：模拟 psycopg2 连接，记录 commit/close 次数，并可配置各种异常。"""

    def __init__(self):
        self.executed = []      # 执行过的 (sql, params) 记录，初始 []（参数需 7 个值）
        self.commits = 0        # commit() 调用次数，初始 0；成功写库后应为 1
        self.closes = 0         # close() 调用次数，初始 0；正常结束应为 1（失败也要关）
        self.execute_exc = None # 非 None 时 execute 抛该异常
        self.fetchone_exc = None  # 非 None 时 fetchone 抛该异常
        self.fetchall_exc = None  # 非 None 时 fetchall 抛该异常
        self.fetchone_value = None  # fetchone 返回的第一列值（例 Decimal("0.004560")）
        self.fetchall_value = []    # fetchall 返回的列表（例 [(date(...), 2, 15000, Decimal("0.031"))]）

    def cursor(self):
        return FakeCursor(self)  # 每次返回一个新假游标，绑定到自己

    def commit(self):
        self.commits += 1  # 记录调用次数

    def close(self):
        self.closes += 1   # 记录调用次数


print("── 1. ensure_table ──")
conn = FakeConn()
with patch.object(lu, "_get_conn", return_value=conn):
    ensure_table()
sql_all = "\n".join(sql for sql, _ in conn.executed)
check("执行了 2 条 SQL（建表 + 建索引）", len(conn.executed), 2)
check("CREATE TABLE IF NOT EXISTS llm_usage", "CREATE TABLE IF NOT EXISTS llm_usage" in sql_all, True)
check("cost_yuan 用 NUMERIC(12, 6)", "NUMERIC(12, 6)" in sql_all, True)
check("created_at 默认 CURRENT_TIMESTAMP", "CURRENT_TIMESTAMP" in sql_all, True)
check("建 created_at 索引", "CREATE INDEX IF NOT EXISTS" in sql_all and "created_at" in sql_all, True)
check("提交事务", conn.commits, 1)
check("关闭连接", conn.closes, 1)

print("\n── 2. extract_usage ──")
msg = AIMessage(
    content="你好",
    usage_metadata={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
    response_metadata={"token_usage": {"prompt_cache_hit_tokens": 800}},
)
check("真实 AIMessage 标准字段 + 缓存命中", extract_usage(msg), (1000, 800, 500))

msg_no_cache = AIMessage(
    content="你好",
    usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
)
check("没有缓存字段时 cache_hit=0", extract_usage(msg_no_cache), (20, 0, 10))

check("空对象返回全 0", extract_usage(object()), (0, 0, 0))
check("usage_metadata=None 不崩",
      extract_usage(SimpleNamespace(usage_metadata=None, response_metadata=None)),
      (0, 0, 0))
check("response_metadata 缺失不崩",
      extract_usage(SimpleNamespace(usage_metadata={"input_tokens": 5, "output_tokens": 2})),
      (5, 0, 2))

fallback = SimpleNamespace(
    usage_metadata={},
    response_metadata={
        "token_usage": {
            "prompt_tokens": 300,
            "completion_tokens": 100,
            "prompt_cache_hit_tokens": 50,
        }
    },
)
check("标准字段为空时从原始响应回退", extract_usage(fallback), (300, 50, 100))

weird = SimpleNamespace(usage_metadata="oops", response_metadata=["bad"])
check("字段类型异常不崩（当 0 处理）", extract_usage(weird), (0, 0, 0))

print("\n── 3. record_usage ──")
rec = UsageRecord(
    model="deepseek-chat",
    prompt_tokens=1000,
    cache_hit_tokens=800,
    completion_tokens=500,
    cost_yuan=0.00456,
    session_id="test-session",
    node_name="router",
)
conn = FakeConn()
with patch.object(lu, "_get_conn", return_value=conn):
    record_usage(rec)
check("执行 1 条 INSERT", len(conn.executed), 1)
sql, params = conn.executed[0]
check("INSERT INTO llm_usage", "INSERT INTO llm_usage" in sql, True)
check("参数顺序正确",
      params,
      ("deepseek-chat", 1000, 800, 500, 0.00456, "test-session", "router"))
check("提交事务", conn.commits, 1)
check("关闭连接", conn.closes, 1)

# 可选字段为 None 也能写
conn = FakeConn()
with patch.object(lu, "_get_conn", return_value=conn):
    record_usage(UsageRecord("deepseek-chat", 10, 0, 5, 0.0001))
check("session_id/node_name 可为 None",
      conn.executed[0][1][5:], (None, None))

# 连库失败：吞异常
with patch.object(lu, "_get_conn", side_effect=RuntimeError("pg down")):
    raised = False
    try:
        record_usage(rec)
    except Exception:
        raised = True
check("_get_conn 失败时吞异常", raised, False)

# 写入失败：吞异常且仍关连接
conn = FakeConn()
conn.execute_exc = RuntimeError("insert failed")
with patch.object(lu, "_get_conn", return_value=conn):
    raised = False
    try:
        record_usage(rec)
    except Exception:
        raised = True
check("INSERT 失败时吞异常", raised, False)
check("INSERT 失败时仍关闭连接", conn.closes, 1)
check("INSERT 失败时不提交", conn.commits, 0)

print("\n── 4. today_cost ──")
conn = FakeConn()
conn.fetchone_value = Decimal("0.004560")
with patch.object(lu, "_get_conn", return_value=conn):
    cost = today_cost()
check("Decimal 转 float", cost, 0.00456)
check("返回值类型是 float", type(cost), float)
sql = conn.executed[0][0]
check("SQL 用 created_at >= CURRENT_DATE", "created_at >= CURRENT_DATE" in sql, True)
check("SQL 不用 DATE(created_at)（避免索引失效）", "DATE(created_at)" not in sql, True)
check("SQL 含 COALESCE(SUM", "COALESCE(SUM(cost_yuan), 0)" in sql, True)
check("关闭连接", conn.closes, 1)

conn = FakeConn()
conn.fetchone_value = Decimal("0")
with patch.object(lu, "_get_conn", return_value=conn):
    check("空表返回 0.0", today_cost(), 0.0)

with patch.object(lu, "_get_conn", side_effect=RuntimeError("pg down")):
    check("连库失败返回 0.0", today_cost(), 0.0)

conn = FakeConn()
conn.fetchone_exc = RuntimeError("query failed")
with patch.object(lu, "_get_conn", return_value=conn):
    check("查询失败返回 0.0", today_cost(), 0.0)
    check("查询失败仍关闭连接", conn.closes, 1)

print("\n── 5. usage_summary ──")
conn = FakeConn()
conn.fetchall_value = [
    (date(2026, 12, 23), 2, 15000, Decimal("0.031000")),
    (date(2026, 12, 24), 1, 100, Decimal("0.000100")),
]
with patch.object(lu, "_get_conn", return_value=conn):
    rows = usage_summary(7)
check("返回 2 天数据", len(rows), 2)
check("day 转 str", rows[0]["day"], "2026-12-23")
check("calls 为 int", (rows[0]["calls"], type(rows[0]["calls"])), (2, int))
check("tokens 为 int", (rows[1]["tokens"], type(rows[1]["tokens"])), (100, int))
check("cost 为 float", (rows[0]["cost"], type(rows[0]["cost"])), (0.031, float))
check("按日期正序", [r["day"] for r in rows], ["2026-12-23", "2026-12-24"])
sql, params = conn.executed[0]
check("SQL 含 make_interval 参数化", "make_interval(days => %s)" in sql, True)
check("days 作为参数传入", params, (7,))
check("SQL 按天分组", "GROUP BY day" in sql, True)
check("SQL 按日期正序", "ORDER BY day" in sql and "DESC" not in sql.upper(), True)
check("关闭连接", conn.closes, 1)

# SUM 返回 NULL 时兜底 0
conn = FakeConn()
conn.fetchall_value = [(date(2026, 12, 24), 0, None, None)]
with patch.object(lu, "_get_conn", return_value=conn):
    rows = usage_summary(7)
check("SUM 为 NULL 时兜底 0", (rows[0]["tokens"], rows[0]["cost"]), (0, 0.0))

with patch.object(lu, "_get_conn", side_effect=RuntimeError("pg down")):
    check("连库失败返回 []", usage_summary(7), [])

conn = FakeConn()
conn.fetchall_exc = RuntimeError("query failed")
with patch.object(lu, "_get_conn", return_value=conn):
    check("查询失败返回 []", usage_summary(7), [])
    check("查询失败仍关闭连接", conn.closes, 1)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
