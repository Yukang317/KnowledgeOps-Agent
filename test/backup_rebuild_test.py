"""
阶段 8.0c 备份与重建测试 — 纯 mock、不连真实 PG / Milvus / MinIO

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/backup_rebuild_test.py
  # 只跑 AI 60% 部分（用户核心函数还没抄完时）：
  cd personal_assistant && PYTHONPATH=. uv run python test/backup_rebuild_test.py ai
  # 只跑用户核心 40% 部分：
  cd personal_assistant && PYTHONPATH=. uv run python test/backup_rebuild_test.py core

覆盖：
  AI 部分：list_source_documents / confirm_destructive / rebuild main /
          make_backup_name / archive_minio_data / upload_to_oss / backup main
  核心部分：reset_collections / rebuild_one / rebuild_all /
          dump_postgres / prune_old_backups / run_backup
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import scripts.backup as backup
import scripts.rebuild_index as rebuild

# 在 main 测试 patch sys.argv 之前先记住过滤参数
FILTER = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("ai", "core") else None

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


# ── rebuild_index.py · AI 部分 ───────────────────────────────────

def test_list_source_documents():
    print("\n[1] list_source_documents")
    docs = [
        {"object_key": "documents/2026/01/a.md", "filename": "a.md"},
        {"object_key": "documents/2026/01/b.pdf", "filename": "b.pdf"},
    ]
    with patch("scripts.rebuild_index.list_documents", return_value=docs):
        check("不传 only 返回全部", len(rebuild.list_source_documents()), 2)
        one = rebuild.list_source_documents("documents/2026/01/a.md")
        check("only 匹配返回 1 条", len(one), 1)
        check("only 返回的正是那条", one[0]["filename"], "a.md")
        missing = rebuild.list_source_documents("documents/not_exist.md")
        check("only 找不到返回空列表", missing, [])


def test_confirm_destructive():
    print("\n[2] confirm_destructive")
    check("assume_yes=True 直接放行", rebuild.confirm_destructive(66, True), True)
    with patch("builtins.input", return_value="yes"):
        check("输入 yes 放行", rebuild.confirm_destructive(66, False), True)
    with patch("builtins.input", return_value="  YES  "):
        check("输入带空格大写 YES 放行", rebuild.confirm_destructive(66, False), True)
    with patch("builtins.input", return_value="y"):
        check("只输入 y 取消", rebuild.confirm_destructive(66, False), False)
    with patch("builtins.input", return_value="no"):
        check("输入 no 取消", rebuild.confirm_destructive(66, False), False)
    with patch("builtins.input", return_value=""):
        check("直接回车取消", rebuild.confirm_destructive(66, False), False)


def test_rebuild_main():
    print("\n[3] rebuild_index.main 退出码")
    with patch("sys.argv", ["rebuild_index.py"]), \
         patch("scripts.rebuild_index.list_source_documents", return_value=[]):
        check("台账为空返回 0", rebuild.main(), 0)

    summary_ok = {"total": 1, "succeeded": 1, "failed": 0,
                  "elapsed_sec": 0.0, "failures": []}
    with patch("sys.argv", ["rebuild_index.py", "--dry-run"]), \
         patch("scripts.rebuild_index.list_source_documents", return_value=[{"object_key": "k", "filename": "a.md"}]), \
         patch("scripts.rebuild_index.confirm_destructive") as mock_confirm, \
         patch("scripts.rebuild_index.rebuild_all", return_value=summary_ok) as mock_all:
        code = rebuild.main()
    check("dry-run 返回 0", code, 0)
    check("dry-run 不调 confirm_destructive", mock_confirm.called, False)
    check("dry-run 把 dry_run=True 传给 rebuild_all", mock_all.call_args.kwargs["dry_run"], True)

    with patch("sys.argv", ["rebuild_index.py"]), \
         patch("scripts.rebuild_index.list_source_documents", return_value=[{"object_key": "k", "filename": "a.md"}]), \
         patch("scripts.rebuild_index.confirm_destructive", return_value=False), \
         patch("scripts.rebuild_index.rebuild_all") as mock_all:
        code = rebuild.main()
    check("用户取消返回 2", code, 2)
    check("取消后不调 rebuild_all", mock_all.called, False)

    summary_fail = {"total": 2, "succeeded": 1, "failed": 1,
                    "elapsed_sec": 1.2, "failures": [{"object_key": "k2", "error": "boom"}]}
    with patch("sys.argv", ["rebuild_index.py", "--yes"]), \
         patch("scripts.rebuild_index.list_source_documents", return_value=[{"object_key": "k", "filename": "a.md"}]), \
         patch("scripts.rebuild_index.rebuild_all", return_value=summary_fail):
        check("有失败返回 1", rebuild.main(), 1)

    with patch("sys.argv", ["rebuild_index.py", "--yes"]), \
         patch("scripts.rebuild_index.list_source_documents", return_value=[{"object_key": "k", "filename": "a.md"}]), \
         patch("scripts.rebuild_index.rebuild_all", return_value=summary_ok):
        check("全成功返回 0", rebuild.main(), 0)


# ── backup.py · AI 部分 ──────────────────────────────────────────

def test_make_backup_name():
    print("\n[4] make_backup_name")
    name = backup.make_backup_name("pg", "dump")
    check("格式是 pg_YYYYMMDD_HHMMSS.dump", bool(re.fullmatch(r"pg_\d{8}_\d{6}\.dump", name)), True)
    name2 = backup.make_backup_name("minio", "tar.gz")
    check("格式是 minio_YYYYMMDD_HHMMSS.tar.gz",
          bool(re.fullmatch(r"minio_\d{8}_\d{6}\.tar\.gz", name2)), True)


def test_archive_minio_data():
    print("\n[5] archive_minio_data")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        missing = tmp_path / "not_exist"
        res = backup.archive_minio_data(tmp_path / "out.tar.gz", missing)
        check("目录不存在 ok=False", res["ok"], False)
        check("错误信息提到不存在", "不存在" in res["error"], True)

        data_dir = tmp_path / "minio"
        (data_dir / "bucket").mkdir(parents=True)
        (data_dir / "bucket" / "a.txt").write_text("hello", encoding="utf-8")
        out = tmp_path / "minio_20261225_030005.tar.gz"
        res = backup.archive_minio_data(out, data_dir)
        check("打包成功 ok=True", res["ok"], True)
        check("文件非空", res["size_bytes"] > 0, True)
        check("返回路径正确", res["path"], str(out))
        with tarfile.open(out, "r:gz") as tar:
            names = tar.getnames()
        check("包内用相对路径 minio/...", any(n == "minio/bucket/a.txt" for n in names), True)
        check("包内没有绝对路径", all(not n.startswith("/") and not n.startswith("root/") for n in names), True)

        # 指纹函数：按内容算 MD5，且跳过 .minio.sys 内部缓存目录
        (data_dir / ".minio.sys").mkdir()
        (data_dir / ".minio.sys" / "usage.json").write_text("{}", encoding="utf-8")
        fp = backup.snapshot_dir_md5(data_dir)
        check("指纹只含业务文件不含 .minio.sys",
              sorted(fp.keys()), ["bucket/a.txt"])
        check("指纹是文件内容 md5",
              fp["bucket/a.txt"], hashlib.md5(b"hello").hexdigest())

        # 打包期间文件被改：返回失败、删掉本次输出、错误信息带变动文件
        out2 = tmp_path / "minio_20261225_030006.tar.gz"
        with patch("scripts.backup.snapshot_dir_md5",
                   side_effect=[{"bucket/a.txt": "old"}, {"bucket/a.txt": "new"}]):
            res = backup.archive_minio_data(out2, data_dir)
        check("打包期间有变化 ok=False", res["ok"], False)
        check("错误信息提到变化", "发生变化" in res["error"], True)
        check("错误信息带变动文件路径", "bucket/a.txt" in res["error"], True)
        check("变化时输出包被删除", out2.exists(), False)

        # 打包异常：同样不残留半截输出文件
        out3 = tmp_path / "minio_20261225_030007.tar.gz"
        with patch("scripts.backup.tarfile.open", side_effect=OSError("disk full")):
            res = backup.archive_minio_data(out3, data_dir)
        check("打包异常 ok=False", res["ok"], False)
        check("异常信息保留", res["error"], "disk full")
        check("异常时不残留输出文件", out3.exists(), False)


def test_upload_to_oss():
    print("\n[6] upload_to_oss")
    with patch.dict(os.environ, {"OSS_BUCKET": "", "OSS_ENDPOINT": ""}):
        res = backup.upload_to_oss(Path("backups/pg_x.dump"), "backups/pg_x.dump")
    check("未配置返回 ok=False", res["ok"], False)
    check("未配置提示文案", "未配置" in res["error"], True)

    env = {"OSS_BUCKET": "my-bucket", "OSS_ENDPOINT": "https://oss-cn-hangzhou.aliyuncs.com"}
    fake_proc = SimpleNamespace(returncode=0, stdout="", stderr="")
    with patch.dict(os.environ, env), \
         patch("scripts.backup.subprocess.run", return_value=fake_proc) as mock_run:
        res = backup.upload_to_oss(Path("backups/pg_x.dump"), "backups/pg_x.dump")
    check("配置齐全上传成功", res["ok"], True)
    check("remote_key 原样返回", res["remote_key"], "backups/pg_x.dump")
    cmd = mock_run.call_args.args[0]
    check("命令用 ossutil cp", cmd[0:2], ["ossutil", "cp"])
    check("目标路径含 bucket 和 key", cmd[3], "oss://my-bucket/backups/pg_x.dump")
    check("带 -f 覆盖参数", cmd[4], "-f")

    fake_fail = SimpleNamespace(returncode=1, stdout="", stderr="  AccessDenied  \n")
    with patch.dict(os.environ, env), \
         patch("scripts.backup.subprocess.run", return_value=fake_fail):
        res = backup.upload_to_oss(Path("x"), "backups/x")
    check("返回码非 0 ok=False", res["ok"], False)
    check("错误信息取 stderr 并去空白", res["error"], "AccessDenied")

    with patch.dict(os.environ, env), \
         patch("scripts.backup.subprocess.run", side_effect=FileNotFoundError()):
        res = backup.upload_to_oss(Path("x"), "backups/x")
    check("找不到 ossutil 返回失败", "找不到 ossutil" in res["error"], True)

    with patch.dict(os.environ, env), \
         patch("scripts.backup.subprocess.run", side_effect=subprocess.TimeoutExpired("ossutil", 600)):
        res = backup.upload_to_oss(Path("x"), "backups/x")
    check("上传超时返回失败", res["error"], "上传超时")


def test_backup_main():
    print("\n[7] backup.main 退出码")
    ok_result = {"ok": True, "steps": [{"step": "pg_dump", "ok": True, "error": None}], "pruned": []}
    with patch("sys.argv", ["backup.py", "--skip-oss"]), \
         patch("scripts.backup.run_backup", return_value=ok_result) as mock_run:
        code = backup.main()
    check("全成功返回 0", code, 0)
    check("--skip-oss 传给 run_backup", mock_run.call_args.kwargs["skip_oss"], True)

    fail_result = {"ok": False, "steps": [{"step": "pg_dump", "ok": False, "error": "boom"}], "pruned": ["old.dump"]}
    with patch("sys.argv", ["backup.py"]), \
         patch("scripts.backup.run_backup", return_value=fail_result) as mock_run:
        code = backup.main()
    check("有步骤失败返回 1", code, 1)
    check("默认不跳过 OSS", mock_run.call_args.kwargs["skip_oss"], False)


# ── rebuild_index.py · 用户核心 40% ──────────────────────────────

def test_reset_collections():
    print("\n[8] reset_collections")
    store = MagicMock()
    docs = [{"object_key": "documents/a.md"}, {"object_key": "documents/b.pdf"}]
    with patch("scripts.rebuild_index.list_source_documents", return_value=docs):
        rebuild.reset_collections(store)
    calls = [c.args[0] for c in store.delete_by_doc_path.call_args_list]
    check("逐个文档调 delete_by_doc_path", calls, ["documents/a.md", "documents/b.pdf"])
    check("最后调 flush 一次", store.flush.call_count, 1)


def test_rebuild_one():
    print("\n[9] rebuild_one")
    indexer = MagicMock()
    indexer.index_document.return_value = {"parent_count": 3, "child_count": 7}
    minio = MagicMock()
    minio.download.return_value = b"hello"
    doc = {"object_key": "documents/a.md", "filename": "a.md"}

    res = rebuild.rebuild_one(indexer, minio, doc)
    check("成功 ok=True", res["ok"], True)
    check("parent_count 取自 index_document", res["parent_count"], 3)
    check("child_count 取自 index_document", res["child_count"], 7)
    check("error 为 None", res["error"], None)
    check("download 传的是 object_key", minio.download.call_args.args[0], "documents/a.md")
    check("index_document 传字节 + 文件名", indexer.index_document.call_args.args, (b"hello", "a.md"))
    # 重建必须复用台账原 object_key，否则 index_document 会按当天日期生成新路径，
    # 与 PG 台账 / BM25 / 引用对不上（2026-12-29 恢复演练前发现）
    check("index_document 透传原 object_key", indexer.index_document.call_args.kwargs, {"object_key": "documents/a.md"})

    bad_minio = MagicMock()
    bad_minio.download.side_effect = RuntimeError("minio down")
    res = rebuild.rebuild_one(indexer, bad_minio, doc)
    check("下载异常被吞掉 ok=False", res["ok"], False)
    check("error 带异常原文", res["error"], "minio down")
    check("失败时计数归零", (res["parent_count"], res["child_count"]), (0, 0))

    bad_indexer = MagicMock()
    bad_indexer.index_document.side_effect = ValueError("parse failed")
    res = rebuild.rebuild_one(bad_indexer, minio, doc)
    check("索引异常被吞掉 ok=False", res["ok"], False)
    check("索引错误原文进 error", res["error"], "parse failed")


def test_rebuild_all():
    print("\n[10] rebuild_all")
    docs = [
        {"object_key": "documents/a.md", "filename": "a.md"},
        {"object_key": "documents/b.md", "filename": "b.md"},
    ]

    with patch("scripts.rebuild_index.DocumentIndexer") as mock_indexer_cls, \
         patch("scripts.rebuild_index.update_document_chunk_counts") as mock_update:
        res = rebuild.rebuild_all(docs, dry_run=True)
    check("dry-run total=2", res["total"], 2)
    check("dry-run succeeded=0", res["succeeded"], 0)
    check("dry-run failed=0", res["failed"], 0)
    check("dry-run elapsed_sec=0.0", res["elapsed_sec"], 0.0)
    check("dry-run failures 为空", res["failures"], [])
    check("dry-run 不创建 DocumentIndexer", mock_indexer_cls.called, False)
    check("dry-run 不回写台账", mock_update.called, False)

    fake_indexer = MagicMock()
    fake_indexer.vector_store = MagicMock()
    fake_indexer.index_document.side_effect = [
        {"parent_count": 1, "child_count": 2},
        RuntimeError("embedding timeout"),
    ]
    fake_minio = MagicMock()
    fake_minio.download.return_value = b"data"
    with patch("scripts.rebuild_index.DocumentIndexer", return_value=fake_indexer), \
         patch("scripts.rebuild_index.MinioClient", return_value=fake_minio), \
         patch("scripts.rebuild_index.reset_collections") as mock_reset, \
         patch("scripts.rebuild_index.update_document_chunk_counts", return_value=1) as mock_update:
        res = rebuild.rebuild_all(docs, dry_run=False)
    check("真实模式 total=2", res["total"], 2)
    check("成功 1 个", res["succeeded"], 1)
    check("失败 1 个", res["failed"], 1)
    check("failures 里是 b.md", res["failures"][0]["object_key"], "documents/b.md")
    check("单个失败后仍继续跑了第 2 个", fake_indexer.index_document.call_count, 2)
    check("reset_collections 复用 indexer.vector_store", mock_reset.call_args.args[0], fake_indexer.vector_store)
    check("最后 flush 一次", fake_indexer.vector_store.flush.call_count, 1)
    check("elapsed_sec 是非负数", res["elapsed_sec"] >= 0, True)
    check("成功文档回写 PG 台账一次", mock_update.call_count, 1)
    check("回写传 object_key + 实际父子块数", mock_update.call_args.args, ("documents/a.md", 1, 2))
    check("无台账回写失败", res["ledger_failed"], 0)


# ── backup.py · 用户核心 40% ─────────────────────────────────────

def test_dump_postgres():
    print("\n[11] dump_postgres")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pg_20261225_030005.dump"

        def fake_success(cmd, **kwargs):
            # 模拟 pg_dump 产出：在 -f 指定的路径写字节
            out.write_bytes(b"PGDMP fake compressed bytes")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        env_before = os.environ.get("PGPASSWORD")
        with patch("scripts.backup.subprocess.run", side_effect=fake_success) as mock_run:
            res = backup.dump_postgres(out)
        check("成功 ok=True", res["ok"], True)
        check("size_bytes 是实际文件大小", res["size_bytes"], len(b"PGDMP fake compressed bytes"))
        check("error 为 None", res["error"], None)
        cmd = mock_run.call_args.args[0]
        check("命令是 pg_dump", cmd[0], "pg_dump")
        check("带 -Fc 压缩格式", "-Fc" in cmd, True)
        check("-f 后跟输出路径", cmd[cmd.index("-f") + 1], str(out))
        check("命令行参数里没有 --password", any(a.startswith("--password") for a in cmd), False)
        check("PGPASSWORD 通过 env 传给子进程", mock_run.call_args.kwargs["env"]["PGPASSWORD"], backup.Config.PG_PASSWORD)
        check("没污染当前进程 os.environ", os.environ.get("PGPASSWORD"), env_before)

        def fake_nonzero(cmd, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="connection refused\n")

        with patch("scripts.backup.subprocess.run", side_effect=fake_nonzero):
            res = backup.dump_postgres(out)
        check("返回码非 0 ok=False", res["ok"], False)
        check("错误信息来自 stderr", res["error"], "connection refused")

        empty_out = Path(tmp) / "empty.dump"
        fake_zero = SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("scripts.backup.subprocess.run", return_value=fake_zero):
            res = backup.dump_postgres(empty_out)
        check("返回成功但文件不存在 → ok=False", res["ok"], False)
        check("空文件错误提示", "为空" in res["error"], True)

        with patch("scripts.backup.subprocess.run", side_effect=FileNotFoundError()):
            res = backup.dump_postgres(out)
        check("找不到 pg_dump → ok=False", res["ok"], False)
        check("提示装 postgresql-client", "postgresql-client" in res["error"], True)

        with patch("scripts.backup.subprocess.run", side_effect=subprocess.TimeoutExpired("pg_dump", 600)):
            res = backup.dump_postgres(out)
        check("超时 → ok=False", res["ok"], False)
        check("超时错误含秒数", "600" in res["error"], True)


def test_prune_old_backups():
    print("\n[12] prune_old_backups")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        names = [
            "pg_20260101_000001.dump",
            "pg_20260102_000001.dump",
            "pg_20260103_000001.dump",
            "pg_20260104_000001.dump",
            "pg_20260105_000001.dump",
        ]
        for n in names:
            (d / n).write_text("x", encoding="utf-8")
        removed = backup.prune_old_backups(d, "pg_*.dump", 3)
        check("删掉最旧 2 份", removed, names[:2])
        remaining = sorted(p.name for p in d.glob("pg_*.dump"))
        check("留下最近 3 份", remaining, names[2:])

        removed_all = backup.prune_old_backups(d, "pg_*.dump", 0)
        check("keep=0 时全删", len(removed_all), 3)
        check("目录里没有剩余", list(d.glob("pg_*.dump")), [])

        (d / "pg_20260101_000001.dump").write_text("x", encoding="utf-8")
        check("keep 大于文件数时不删", backup.prune_old_backups(d, "pg_*.dump", 5), [])
        check("文件仍在", (d / "pg_20260101_000001.dump").exists(), True)


def test_run_backup():
    print("\n[13] run_backup 主流程")
    with tempfile.TemporaryDirectory() as tmp:
        fake_dir = Path(tmp) / "backups"
        with patch("scripts.backup.BACKUP_DIR", fake_dir), \
             patch("scripts.backup.dump_postgres", return_value={"ok": True, "path": str(fake_dir / "pg_x.dump"), "size_bytes": 10, "error": None}), \
             patch("scripts.backup.archive_minio_data", return_value={"ok": True, "path": str(fake_dir / "minio_x.tar.gz"), "size_bytes": 20, "error": None}), \
             patch("scripts.backup.upload_to_oss", return_value={"ok": True, "remote_key": "backups/x", "error": None}) as mock_upload, \
             patch("scripts.backup.prune_old_backups", return_value=[]) as mock_prune:
            res = backup.run_backup()
        check("整体 ok=True", res["ok"], True)
        check("steps = pg + minio + 2 次上传（没有无限循环）", len(res["steps"]), 4)
        check("上传调了 2 次", mock_upload.call_count, 2)
        check("prune 调了 2 次（pg + minio 各一次）", mock_prune.call_count, 2)
        step_names = [s["step"] for s in res["steps"]]
        check("步骤名含 pg_dump", "pg_dump" in step_names, True)
        check("步骤名含 minio_archive", "minio_archive" in step_names, True)
        check("步骤名含 oss_upload", any(n.startswith("oss_upload:") for n in step_names), True)

        with patch("scripts.backup.BACKUP_DIR", fake_dir), \
             patch("scripts.backup.dump_postgres", return_value={"ok": False, "path": str(fake_dir / "pg_x.dump"), "size_bytes": 0, "error": "pg down"}), \
             patch("scripts.backup.archive_minio_data", return_value={"ok": True, "path": str(fake_dir / "minio_x.tar.gz"), "size_bytes": 20, "error": None}), \
             patch("scripts.backup.upload_to_oss", return_value={"ok": True, "remote_key": "backups/minio_x.tar.gz", "error": None}) as mock_upload, \
             patch("scripts.backup.prune_old_backups", return_value=[]):
            res = backup.run_backup()
        check("PG 失败整体 ok=False", res["ok"], False)
        check("PG 失败不阻挡 MinIO 步骤", any(s["step"] == "minio_archive" for s in res["steps"]), True)
        check("只上传成功产出的 MinIO 备份", mock_upload.call_count, 1)

        with patch("scripts.backup.BACKUP_DIR", fake_dir), \
             patch("scripts.backup.dump_postgres", return_value={"ok": True, "path": str(fake_dir / "pg_x.dump"), "size_bytes": 10, "error": None}), \
             patch("scripts.backup.archive_minio_data") as mock_archive, \
             patch("scripts.backup.upload_to_oss", return_value={"ok": True, "remote_key": "backups/pg_x.dump", "error": None}), \
             patch("scripts.backup.prune_old_backups", return_value=[]):
            res = backup.run_backup(skip_minio=True, skip_oss=True)
        check("skip_minio 时不打包 MinIO", mock_archive.called, False)
        check("skip_oss + skip_minio 只有 1 步", len(res["steps"]), 1)


def main():
    if FILTER != "core":
        test_list_source_documents()
        test_confirm_destructive()
        test_rebuild_main()
        test_make_backup_name()
        test_archive_minio_data()
        test_upload_to_oss()
        test_backup_main()
    if FILTER != "ai":
        test_reset_collections()
        test_rebuild_one()
        test_rebuild_all()
        test_dump_postgres()
        test_prune_old_backups()
        test_run_backup()

    print(f"\n{'=' * 50}")
    print(f"通过 {passed} / 失败 {failed}（共 {passed + failed}）")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
