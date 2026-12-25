"""
阶段 8.0a 检查点持久化测试 — 纯 mock、不连真实 PG、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/checkpointer_test.py

覆盖：
  1. build_pg_uri：普通配置拼接 / 特殊字符 URL 编码 / 必填项缺失抛 ValueError
  2. get_pool：ConnectionPool 参数（autocommit / prepare_threshold / 池大小）与单例缓存
  3. get_checkpointer：PostgresSaver(pool) + setup() 调用一次 + 单例 + 失败不缓存
  4. reset_checkpointer：关闭池子并清空两个单例
  5. checkpointer_health：成功返回池占用 / 失败吞异常返回 ok=False
  6. 并发：多线程同时首次调用 get_pool 只创建一个池
"""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

from agent import checkpointer as ck
from agent.checkpointer import (
    build_pg_uri,
    checkpointer_health,
    get_checkpointer,
    get_pool,
    reset_checkpointer,
)
from rag.config import Config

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


class FakePool:
    """假连接池：代替真实 psycopg3 的 ConnectionPool，不连 PG，只记录构造参数与调用情况。"""

    instances: list["FakePool"] = []  # 记录构造过多少个假池子，用来断言「只创建 1 次」
    init_delay = 0.0                  # 构造时人为 sleep 秒数，用于并发双检锁测试（默认 0 不睡）

    def __init__(self, **kwargs):
        # kwargs 此刻值例：{"conninfo": "postgresql://u:p@h:1/d", "min_size": 1, "max_size": 10, ...}
        if FakePool.init_delay:
            time.sleep(FakePool.init_delay)  # 模拟建池耗时，让多个线程有时间同时进入 get_pool
        self.kwargs = kwargs                # 保存构造参数，后面检查 autocommit / prepare_threshold 等
        self.closed = False                 # 是否调用过 close()（初始 False）
        self.connection_calls = []          # 每次 connection(timeout=...) 传进来的 timeout 值列表
        self.connection_exc = None          # 非 None 时模拟 connection() 抛这个异常
        self.executed = []                  # 记录 execute 执行过的 SQL 字符串
        self.cursor_raises = False          # True 时模拟 execute 抛异常
        FakePool.instances.append(self)     # 记下这次构造

    def connection(self, timeout=None):
        """模拟 `with pool.connection(timeout=...) as conn:` 的上下文管理器行为。"""
        self.connection_calls.append(timeout)  # 记录本次传入的 timeout，健康检查用例断言它是 3.0
        if self.connection_exc:
            raise self.connection_exc          # 模拟池已关闭/PG 断开

        pool = self  # 闭包里的 self 名字；下面 execute 要往 pool.executed 里记录
        cursor = MagicMock()
        cursor.__enter__.return_value = cursor   # 让 `with conn.cursor() as cur:` 的 cur 就是 cursor
        cursor.__exit__.return_value = False     # with 退出时不吞异常

        def execute(sql):
            pool.executed.append(sql)  # 记录执行过的 SQL，此刻值例：["SELECT 1"]
            if pool.cursor_raises:
                raise RuntimeError("exec boom")

        cursor.execute.side_effect = execute
        cursor.fetchone.return_value = (1,)  # SELECT 1 的返回结果，此刻值：(1,)

        conn = MagicMock()
        conn.cursor.return_value = cursor
        conn.__enter__.return_value = conn     # 让 `with pool.connection(...) as conn:` 的 conn 就是 conn
        conn.__exit__.return_value = False
        return conn  # 返回 context manager 对象；在 with 里 __enter__ 会给出它自己

    def close(self):
        self.closed = True  # 记录 close() 被调用，断言 reset_checkpointer() 关掉池子

    def get_stats(self):
        # 模拟 psycopg_pool 的 get_stats() 返回：此刻值 pool_size=3（共 3 条连接）、pool_available=2（空闲 2 条）
        return {"pool_size": 3, "pool_available": 2}


def reset_all():
    """测试间清理：清空模块级单例并重置 FakePool 记录，避免上一个用例残留。"""
    ck._pool = None
    ck._checkpointer = None
    FakePool.instances = []


print("── 1. build_pg_uri ──")
with patch.object(Config, "PG_HOST", "127.0.0.1"), \
     patch.object(Config, "PG_PORT", "15433"), \
     patch.object(Config, "PG_DATABASE", "personal_assistant"), \
     patch.object(Config, "PG_USER", "postgres"), \
     patch.object(Config, "PG_PASSWORD", "postgres"):
    check("普通配置拼接",
          build_pg_uri(),
          "postgresql://postgres:postgres@127.0.0.1:15433/personal_assistant")

with patch.object(Config, "PG_DATABASE", "personal_assistant"), \
     patch.object(Config, "PG_USER", "postgres"), \
     patch.object(Config, "PG_PASSWORD", "p@ss:/#"):
    uri = build_pg_uri()
    check("密码特殊字符被编码", "p%40ss%3A%2F%23" in uri, True)
    check("编码后仍能按 @ 正确切分", uri.split("@")[-1], "127.0.0.1:15433/personal_assistant")

with patch.object(Config, "PG_DATABASE", "personal_assistant"), \
     patch.object(Config, "PG_USER", "postgres"), \
     patch.object(Config, "PG_PASSWORD", None):
    check("密码为 None 时不崩（当空串处理）",
          build_pg_uri(),
          "postgresql://postgres:@127.0.0.1:15433/personal_assistant")

with patch.object(Config, "PG_DATABASE", ""):
    raised = False
    try:
        build_pg_uri()
    except ValueError:
        raised = True
    check("PG_DATABASE 缺失抛 ValueError", raised, True)

with patch.object(Config, "PG_DATABASE", "personal_assistant"), \
     patch.object(Config, "PG_USER", ""):
    raised = False
    try:
        build_pg_uri()
    except ValueError:
        raised = True
    check("PG_USER 缺失抛 ValueError", raised, True)

print("\n── 2. get_pool ──")
reset_all()
with patch.object(ck, "ConnectionPool", FakePool), \
     patch.object(ck, "build_pg_uri", return_value="postgresql://u:p@h:1/d"):
    p1 = get_pool()
    p2 = get_pool()
    check("返回同一个池实例", p1 is p2, True)
    check("ConnectionPool 只构造 1 次", len(FakePool.instances), 1)
    kwargs = FakePool.instances[0].kwargs
    check("conninfo 来自 build_pg_uri", kwargs["conninfo"], "postgresql://u:p@h:1/d")
    check("min_size", kwargs["min_size"], ck.PG_POOL_MIN_SIZE)
    check("max_size", kwargs["max_size"], ck.PG_POOL_MAX_SIZE)
    check("timeout", kwargs["timeout"], ck.PG_POOL_TIMEOUT)
    check("显式 open=True", kwargs["open"], True)
    check("autocommit=True", kwargs["kwargs"]["autocommit"], True)
    check("prepare_threshold=0", kwargs["kwargs"]["prepare_threshold"], 0)

print("\n── 6. 并发双检锁 ──")
reset_all()
FakePool.init_delay = 0.05
with patch.object(ck, "ConnectionPool", FakePool), \
     patch.object(ck, "build_pg_uri", return_value="postgresql://u:p@h:1/d"):
    barrier = threading.Barrier(6)
    results = []
    errors = []

    def worker():
        try:
            barrier.wait()
            results.append(get_pool())
        except Exception as exc:  # pragma: no cover - 失败时要能看到原因
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("并发调用无异常", errors, [])
    check("所有线程拿到同一个池", len({id(r) for r in results}), 1)
    check("ConnectionPool 只构造 1 次", len(FakePool.instances), 1)
FakePool.init_delay = 0.0

print("\n── 3. get_checkpointer ──")
reset_all()


class FakeSaver:
    def __init__(self, pool):
        self.pool = pool
        self.setup_calls = 0
        self.setup_exc = None

    def setup(self):
        self.setup_calls += 1
        if self.setup_exc:
            raise self.setup_exc


fake_pool = FakePool()
with patch.object(ck, "get_pool", return_value=fake_pool), \
     patch.object(ck, "PostgresSaver", FakeSaver):
    s1 = get_checkpointer()
    s2 = get_checkpointer()
    check("返回同一个 saver 实例", s1 is s2, True)
    check("saver 拿到的是 get_pool() 的池", s1.pool is fake_pool, True)
    check("setup() 只调用一次", s1.setup_calls, 1)

# setup 失败：异常抛出，且不缓存坏实例
reset_all()
fake_pool = FakePool()
FakeSaver.setup_exc = None


class FailingSaver(FakeSaver):
    def setup(self):
        self.setup_calls += 1
        raise RuntimeError("pg down")


with patch.object(ck, "get_pool", return_value=fake_pool), \
     patch.object(ck, "PostgresSaver", FailingSaver):
    raised = False
    try:
        get_checkpointer()
    except RuntimeError as exc:
        raised = (str(exc) == "pg down")
    check("setup 失败抛异常", raised, True)
    check("失败后不缓存 _checkpointer", ck._checkpointer, None)

print("\n── 4. reset_checkpointer ──")
reset_all()
pool = FakePool()
saver = FakeSaver(pool)
ck._pool = pool
ck._checkpointer = saver
reset_checkpointer()
check("_checkpointer 被清空", ck._checkpointer, None)
check("_pool 被清空", ck._pool, None)
check("池子 close() 被调用", pool.closed, True)

# 未初始化时调用 reset 不应报错
reset_all()
raised = False
try:
    reset_checkpointer()
except Exception:
    raised = True
check("空单例调用 reset 不报错", raised, False)

print("\n── 5. checkpointer_health ──")
reset_all()
pool = FakePool()
with patch.object(ck, "get_pool", return_value=pool):
    res = checkpointer_health()
    check("ok=True", res["ok"], True)
    check("pool_size", res["pool_size"], 3)
    check("pool_available", res["pool_available"], 2)
    check("error=None", res["error"], None)
    check("执行了 SELECT 1", pool.executed, ["SELECT 1"])
    check("健康检查使用短超时", pool.connection_calls, [ck._HEALTH_CONN_TIMEOUT])

# get_pool 抛异常 → 吞异常返回 ok=False
reset_all()
with patch.object(ck, "get_pool", side_effect=RuntimeError("connect refused")):
    res = checkpointer_health()
    check("连不上时 ok=False", res["ok"], False)
    check("错误信息带原因", "connect refused" in (res["error"] or ""), True)
    check("连不上时 pool_size=0", res["pool_size"], 0)

# 池连上了但 SELECT 1 失败 → 同样吞异常
reset_all()
pool = FakePool()
pool.cursor_raises = True
with patch.object(ck, "get_pool", return_value=pool):
    res = checkpointer_health()
    check("查询失败时 ok=False", res["ok"], False)
    check("查询失败时 error 带原因", "exec boom" in (res["error"] or ""), True)

# 池被关闭（PoolClosed）也走异常分支
reset_all()
pool = FakePool()
pool.connection_exc = RuntimeError("pool is closed")
with patch.object(ck, "get_pool", return_value=pool):
    res = checkpointer_health()
    check("池关闭时 ok=False", res["ok"], False)

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
