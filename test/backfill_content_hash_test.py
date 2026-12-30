"""回填脚本 scripts/backfill_content_hash.py 的单测（纯 mock，不连 PG/MinIO）。

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/backfill_content_hash_test.py

覆盖：重复 hash 检测、UPDATE 只填空值的 SQL 守卫、有重复/失败时拒绝写入、dry-run 不写库。
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import scripts.backfill_content_hash as bf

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


def test_find_duplicate_groups():
    print("\n[1] find_duplicate_groups")
    items = [
        {"object_key": "k1", "content_hash": "a" * 64},
        {"object_key": "k2", "content_hash": "b" * 64},
        {"object_key": "k3", "content_hash": "a" * 64},
    ]
    dups = bf.find_duplicate_groups(items)
    check("两个同 hash 被分到一组", dups.get("a" * 64), ["k1", "k3"])
    check("唯一 hash 不进重复组", "b" * 64 in dups, False)
    check("全不同返回空 dict", bf.find_duplicate_groups([items[0], items[1]]), {})


def test_update_empty_content_hash():
    print("\n[2] update_empty_content_hash SQL 守卫")
    cur = MagicMock()
    cur.rowcount = 1
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    affected = bf.update_empty_content_hash(conn, "documents/2026/07/a.md", "h" * 64)
    sql, params = cur.execute.call_args.args
    check("返回受影响行数", affected, 1)
    check("SQL 带 content_hash = '' 幂等守卫", "content_hash = ''" in sql, True)
    check("参数顺序为 hash, object_key", params, ("h" * 64, "documents/2026/07/a.md"))


def test_main_refuses_duplicate_or_failure():
    print("\n[3] main 守卫：重复/解析失败不写库")

    def run_main(docs, side_effect):
        with patch.object(sys, "argv", ["backfill_content_hash.py", "--dry-run"]), \
             patch.object(bf, "list_documents", return_value=docs), \
             patch.object(bf, "MinioClient"), \
             patch.object(bf, "DocumentParserCoordinator"), \
             patch.object(bf, "compute_doc_hash", side_effect=side_effect), \
             patch.object(bf, "_get_conn") as mock_conn:
            code = bf.main()
        return code, mock_conn.called

    docs = [
        {"object_key": "k1", "filename": "a.md", "file_type": ".md", "content_hash": ""},
        {"object_key": "k2", "filename": "b.md", "file_type": ".md", "content_hash": ""},
    ]
    code, wrote = run_main(docs, ["a" * 64, "a" * 64])
    check("重复 hash 返回 1", code, 1)
    check("重复 hash 不打开写连接", wrote, False)

    code, wrote = run_main(docs, ["a" * 64, ValueError("解析后内容为空")])
    check("解析失败返回 1", code, 1)
    check("解析失败不打开写连接", wrote, False)

    code, wrote = run_main(docs, ["a" * 64, "b" * 64])
    check("dry-run 正常返回 0", code, 0)
    check("dry-run 不打开写连接", wrote, False)


if __name__ == "__main__":
    test_find_duplicate_groups()
    test_update_empty_content_hash()
    test_main_refuses_duplicate_or_failure()
    print("\n" + "=" * 50)
    print(f"通过 {passed} / 失败 {failed}（共 {passed + failed}）")
    sys.exit(1 if failed else 0)
