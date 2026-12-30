"""scripts/reconcile_ledger.py 的 diff_counts 单测（纯函数，不连 PG / Milvus）。

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/reconcile_ledger_test.py
"""

from __future__ import annotations

import sys

import scripts.reconcile_ledger as rl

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


def test_diff_counts():
    print("\n[1] diff_counts")
    ledger = {
        "k1": {"filename": "a.md", "parent_count": 2, "child_count": 8},
        "k2": {"filename": "b.md", "parent_count": 5, "child_count": 20},
        "k3": {"filename": "c.md", "parent_count": 1, "child_count": 2},
    }
    actual = {
        "k1": {"parent_count": 2, "child_count": 8},   # 一致
        "k2": {"parent_count": 4, "child_count": 16},  # 不一致
        "k4": {"parent_count": 1, "child_count": 1},   # Milvus 孤儿
    }
    diff = rl.diff_counts(ledger, actual)
    check("识别 1 篇不一致", len(diff["mismatches"]), 1)
    m = diff["mismatches"][0]
    check("不一致对象是 k2", m["object_key"], "k2")
    check("带出 PG 旧值", (m["ledger_parent"], m["ledger_child"]), (5, 20))
    check("带出 Milvus 实际值", (m["actual_parent"], m["actual_child"]), (4, 16))
    check("识别 PG 有但 Milvus 无", diff["missing_in_milvus"], ["k3"])
    check("识别 Milvus 有但 PG 无", diff["orphan_in_milvus"], ["k4"])
    check("全一致返回空 diff", rl.diff_counts({"k1": ledger["k1"]}, {"k1": actual["k1"]}),
          {"mismatches": [], "missing_in_milvus": [], "orphan_in_milvus": []})


if __name__ == "__main__":
    test_diff_counts()
    print("\n" + "=" * 50)
    print(f"通过 {passed} / 失败 {failed}（共 {passed + failed}）")
    sys.exit(1 if failed else 0)
