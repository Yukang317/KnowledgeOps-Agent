"""
阶段 8.1 #19 db.py 连接池测试 — 纯 mock、不连真实 PG、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/db_pool_test.py

覆盖：
  1. _PooledConnection：属性转发（cursor/commit）、close() 归还池子（不真关物理连接）、重复 close 只还一次
  2. 未提交事务（STATUS_IN_TRANSACTION）归还前先 rollback；正常已 commit 的连接不 rollback
  3. 已断开的连接（closed != 0）归还时 close=True（池子丢弃）；rollback 失败也按坏连接丢弃
  4. _get_conn：池可用时从池借并包一层；池为 None 时退回直连；池 getconn 失败时退回直连
  5. _get_pool：创建成功缓存单例；创建失败返回 None
"""

from __future__ import annotations

from unittest.mock import patch

import psycopg2.extensions

import db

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


class FakePooledConn:
    """模拟 psycopg2 连接：status / closed / cursor / commit / rollback / close。"""

    def __init__(self, status=psycopg2.extensions.STATUS_READY, closed=0):
        self.status = status
        self.closed = closed
        self.commits = 0
        self.rollbacks = 0
        self.closes = 0
        self.rollback_exc = None

    def cursor(self):
        return "fake-cursor"

    def commit(self):
        self.commits += 1

    def rollback(self):
        if self.rollback_exc:
            raise self.rollback_exc
        self.rollbacks += 1

    def close(self):
        self.closes += 1


class FakePool:
    def __init__(self, conn=None, get_exc=None):
        self.conn = conn
        self.get_exc = get_exc
        self.getconn_calls = 0
        self.putconn_calls = []

    def getconn(self):
        self.getconn_calls += 1
        if self.get_exc:
            raise self.get_exc
        return self.conn

    def putconn(self, conn, close=False):
        self.putconn_calls.append((conn, close))


print("── 1. _PooledConnection 基本行为 ──")
conn = FakePooledConn(status=psycopg2.extensions.STATUS_READY)
pool = FakePool(conn)
wrapped = db._PooledConnection(conn, pool)
check("cursor() 转发给真连接", wrapped.cursor(), "fake-cursor")
wrapped.commit()
check("commit() 转发给真连接", conn.commits, 1)
wrapped.close()
check("close() 归还池子 1 次", len(pool.putconn_calls), 1)
check("归还的是原连接对象", pool.putconn_calls[0][0] is conn, True)
check("干净连接 close=False", pool.putconn_calls[0][1], False)
check("物理连接没有被真正 close", conn.closes, 0)
wrapped.close()
check("重复 close() 不会重复归还", len(pool.putconn_calls), 1)

print("\n── 2. 未提交事务先 rollback ──")
conn = FakePooledConn(status=psycopg2.extensions.STATUS_IN_TRANSACTION)
pool = FakePool(conn)
wrapped = db._PooledConnection(conn, pool)
wrapped.close()
check("归还前 rollback 了一次", conn.rollbacks, 1)
check("putconn 仍 close=False", pool.putconn_calls[0][1], False)

print("\n── 3. 坏连接丢弃 ──")
conn = FakePooledConn(closed=1)
pool = FakePool(conn)
db._PooledConnection(conn, pool).close()
check("已断开的连接 putconn(close=True)", pool.putconn_calls[0][1], True)

conn = FakePooledConn(status=psycopg2.extensions.STATUS_IN_TRANSACTION)
conn.rollback_exc = RuntimeError("rollback boom")
pool = FakePool(conn)
db._PooledConnection(conn, pool).close()
check("rollback 失败按坏连接 putconn(close=True)", pool.putconn_calls[0][1], True)

print("\n── 4. _get_conn 借/退/回退 ──")
conn = FakePooledConn()
pool = FakePool(conn)
with patch.object(db, "_get_pool", return_value=pool):
    got = db._get_conn()
check("从池里借到连接", pool.getconn_calls, 1)
check("返回的是 _PooledConnection 包装", isinstance(got, db._PooledConnection), True)
got.close()
check("包装 close() 后归还池子", len(pool.putconn_calls), 1)

sentinel = object()
with patch.object(db, "_get_pool", return_value=None), \
     patch.object(db.psycopg2, "connect", return_value=sentinel) as connect_mock:
    got = db._get_conn()
check("池为 None 时退回直连", got is sentinel, True)
check("直连传了 PG 参数", connect_mock.call_args.kwargs.get("dbname"), db.Config.PG_DATABASE)

pool = FakePool(get_exc=RuntimeError("pool exhausted"))
with patch.object(db, "_get_pool", return_value=pool), \
     patch.object(db.psycopg2, "connect", return_value=sentinel):
    got = db._get_conn()
check("getconn 失败时退回直连", got is sentinel, True)

print("\n── 5. _get_pool 单例与失败兜底 ──")
db._conn_pool = None
fake_pool = FakePool()
with patch.object(db.psycopg2.pool, "ThreadedConnectionPool", return_value=fake_pool) as pool_cls:
    p1 = db._get_pool()
    p2 = db._get_pool()
check("首次创建池", pool_cls.call_count, 1)
check("返回同一个池对象", p1 is p2, True)
check("池参数 min=1 max=10", pool_cls.call_args.args, (1, 10))

db._conn_pool = None
with patch.object(db.psycopg2.pool, "ThreadedConnectionPool", side_effect=RuntimeError("pg down")):
    p = db._get_pool()
check("建池失败返回 None", p, None)
check("失败后 _conn_pool 保持 None", db._conn_pool, None)

db._conn_pool = None

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
