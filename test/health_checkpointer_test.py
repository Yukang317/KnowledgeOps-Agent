"""
健康检查第 6 项 checkpointer 测试 — 纯 mock、不连真实 PG、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/health_checkpointer_test.py

覆盖：
  1. CHECKS 注册了 checkpointer，且指向可调用对象
  2. check_checkpointer 成功：标准格式 + 透出 pool_size / pool_available
  3. check_checkpointer 底层返回 ok=False：错误信息进 message，池字段为 0
  4. check_checkpointer 底层抛异常：包装函数自己兜底，仍返回标准格式
  5. get_health_status：全绿 status=ok / 有一项红 status=degraded
  6. get_health_status：单检查卡死超过 8 秒 deadline → 标记「检查超时」
"""

from __future__ import annotations

import time
from unittest.mock import patch

import agent.health as health
from agent.health import CHECKS, check_checkpointer, get_health_status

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


def _ok_result() -> dict:
    """假 checkpointer_health 成功返回值；此刻值例：池里 3 条连接、2 条空闲。"""
    return {"ok": True, "pool_size": 3, "pool_available": 2, "error": None}


def test_checks_registration():
    print("\n[1] CHECKS 注册")
    check("CHECKS 含 checkpointer 键", "checkpointer" in CHECKS, True)
    check("CHECKS['checkpointer'] 就是 check_checkpointer", CHECKS["checkpointer"] is check_checkpointer, True)
    check("CHECKS 共 7 项（含 #19 llm_budget）", len(CHECKS), 7)


def test_check_checkpointer_success():
    print("\n[2] check_checkpointer 成功")
    with patch("agent.checkpointer.checkpointer_health", return_value=_ok_result()):
        res = check_checkpointer()
    check("ok=True", res["ok"], True)
    check("message 拼成 pool=3/2", res["message"], "pool=3/2")
    check("pool_size 透出", res["pool_size"], 3)
    check("pool_available 透出", res["pool_available"], 2)
    check("latency_ms 是 int 且 >= 0", isinstance(res["latency_ms"], int) and res["latency_ms"] >= 0, True)


def test_check_checkpointer_failure():
    print("\n[3] check_checkpointer 底层返回 ok=False")
    fake = {"ok": False, "pool_size": 0, "pool_available": 0, "error": "connection refused"}
    with patch("agent.checkpointer.checkpointer_health", return_value=fake):
        res = check_checkpointer()
    check("ok=False", res["ok"], False)
    check("message 带错误原文", res["message"], "connection refused")
    check("pool_size=0", res["pool_size"], 0)
    check("pool_available=0", res["pool_available"], 0)


def test_check_checkpointer_exception():
    print("\n[4] check_checkpointer 底层抛异常")
    with patch("agent.checkpointer.checkpointer_health", side_effect=RuntimeError("boom")):
        res = check_checkpointer()
    check("ok=False", res["ok"], False)
    check("message 带异常文本", res["message"], "boom")
    check("仍返回 latency_ms", isinstance(res["latency_ms"], int), True)


def _all_ok_checks() -> dict:
    """7 个假检查函数，全部返回 ok=True；此刻值：每个调用返回 {"ok": True, ...}。"""
    names = ["postgresql", "milvus", "minio", "llm", "embedding", "checkpointer", "llm_budget"]
    return {n: (lambda _n=n: {"ok": True, "latency_ms": 1, "message": f"{_n} ok"}) for n in names}


def test_get_health_status_all_ok():
    print("\n[5a] get_health_status 全绿")
    with patch.dict(health.CHECKS, _all_ok_checks(), clear=True):
        res = get_health_status()
    check("status=ok", res["status"], "ok")
    check("checks 有 7 项", len(res["checks"]), 7)
    check("含 checkpointer 项", "checkpointer" in res["checks"], True)


def test_get_health_status_degraded():
    print("\n[5b] get_health_status 有一项红")
    fakes = _all_ok_checks()
    fakes["checkpointer"] = lambda: {"ok": False, "latency_ms": 1, "message": "PG down"}
    with patch.dict(health.CHECKS, fakes, clear=True):
        res = get_health_status()
    check("status=degraded", res["status"], "degraded")
    check("checkpointer 项 ok=False", res["checks"]["checkpointer"]["ok"], False)


def test_get_health_status_timeout():
    print("\n[6] get_health_status 单检查超时")

    def slow():
        time.sleep(0.5)  # 比下面改小的 deadline 长，必然触发 FutureTimeout
        return {"ok": True, "latency_ms": 500, "message": "slow"}

    fakes = _all_ok_checks()
    fakes["checkpointer"] = slow
    with patch.dict(health.CHECKS, fakes, clear=True), patch.object(health, "CHECK_TIMEOUT_SEC", 0.1):
        res = get_health_status()
    check("超时项 ok=False", res["checks"]["checkpointer"]["ok"], False)
    check("message 标明检查超时", "检查超时" in res["checks"]["checkpointer"]["message"], True)
    check("整体 degraded", res["status"], "degraded")


if __name__ == "__main__":
    test_checks_registration()
    test_check_checkpointer_success()
    test_check_checkpointer_failure()
    test_check_checkpointer_exception()
    test_get_health_status_all_ok()
    test_get_health_status_degraded()
    test_get_health_status_timeout()
    print(f"\n结果：{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
