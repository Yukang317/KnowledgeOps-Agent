"""
数据备份 — 阶段 8.0c

一句话：把「丢了就再也回不来」的东西打包送到阿里云 OSS。

## 备份什么、不备份什么

    PostgreSQL   备份  ← 对话记录、文档台账、检查点、成本流水，都是源数据
    MinIO        备份  ← 原始文件，最不能丢的东西
    Milvus       不备份 ← 派生数据，跑 scripts/rebuild_index.py 就能重算出来

Milvus 不备份是**刻意的决定**，不是偷懒。它数据量最大（每个 chunk 一个
1024 维向量）、备份最麻烦（要停写或者做一致性快照），而恢复成本很低
（重建脚本跑一遍）。用「可重建性」换掉「必须备份」，是这个方案里
最值得讲的一个设计。

## 3-2-1 原则在本项目的落地

    3 份数据：ECS 本地 + OSS + （阶段 8.6 之后）家里的电脑
    2 种介质：云盘 + 对象存储
    1 份异地：OSS 在另一个可用区

ECS 只剩两个多月就到期，所以 OSS 这一份不只是「备份」，
它同时是**搬家的行李箱**——阶段 8.6 迁移到本地电脑时，
恢复流程和灾备恢复流程是同一套。写一次手册，两个场景都能用。

## 成本约束

OSS 标准存储约 0.12 元/GB/月。验收标准是「月成本 < 2 元」，
也就是总量控制在 15GB 以内。所以：
  - PG dump 必须压缩（-Fc 自带压缩，通常能压到十分之一）
  - 旧备份要自动清理，只保留最近 N 份
  - MinIO 增量同步，不要每次全量上传

## 用法

    # 只备份 PG，本地留档不上传（先验证流程）
    uv run scripts/backup.py --skip-oss

    # 完整备份并上传
    uv run scripts/backup.py

    # 放进 crontab，每天凌晨 3 点
    0 3 * * * cd /root/assistant/personal_assistant && \\
      .venv/bin/python scripts/backup.py >> logs/backup.log 2>&1

⚠️ 没做过恢复演练的备份等于没有备份。
   写完这个脚本，必须真的删一次数据再恢复一遍，流程记进 docs/runbook.md。
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.config import Config

logger = logging.getLogger(__name__)

# ── 备份参数 ──────────────────────────────────────────────────────

# 本地备份落盘目录（项目根下的 backups/，已存在）
BACKUP_DIR: Path = Path(__file__).resolve().parent.parent / "backups"

# 本地保留最近几份，超出的删掉（省 ECS 磁盘）
KEEP_LOCAL_COPIES: int = 3

# OSS 上保留最近几份
KEEP_OSS_COPIES: int = 7

# pg_dump 超时（秒）。数据量不大，10 分钟足够；
# 设超时是为了避免 cron 任务卡死后越堆越多
PG_DUMP_TIMEOUT: int = 600


def make_backup_name(prefix: str, suffix: str) -> str:
    """生成带时间戳的备份文件名。

    格式：`{prefix}_20260915_103000.{suffix}`

    时间戳用 `YYYYMMDD_HHMMSS` 而不是 ISO 格式，是因为 ISO 里的冒号
    在某些文件系统和对象存储的 key 里会出问题。而且这个格式按字典序
    排列恰好就是按时间排列，清理旧备份时直接 sorted() 就行，不用解析日期。

    Args:
        prefix: 文件名前缀，如 "pg" 或 "minio"。
        suffix: 扩展名（不含点），如 "dump" 或 "tar.gz"。

    Returns:
        str: 完整文件名。
    """
    # TODO(human): 用 datetime.now().strftime("%Y%m%d_%H%M%S") 拼出文件名


def dump_postgres(output_path: Path) -> dict[str, Any]:
    """用 pg_dump 导出整个数据库。

    命令形如：
        pg_dump -h 127.0.0.1 -p 15433 -U postgres -d personal_assistant \\
                -Fc -f /path/to/pg_20260915_030000.dump

    `-Fc` 是自定义压缩格式，比默认的纯 SQL 文本小一个数量级，
    而且恢复时可以用 pg_restore 选择性恢复某几张表。

    **密码不能写在命令行参数里**（`ps` 命令能看到所有进程的完整命令行，
    等于把数据库密码广播给机器上所有用户）。正确做法是通过环境变量
    `PGPASSWORD` 传给子进程——用 `subprocess.run(env=...)` 传一份
    临时环境，不要污染当前进程的 os.environ。

    Args:
        output_path: 导出文件的完整路径。

    Returns:
        dict: {"ok": bool, "path": str, "size_bytes": int, "error": str | None}

    Raises:
        不抛异常。失败信息放在返回值里，让调用方决定是中止还是继续。
    """
    # TODO(human): 组装 pg_dump 命令列表，用 os.environ.copy() 加 PGPASSWORD，
    #              subprocess.run(capture_output=True, timeout=PG_DUMP_TIMEOUT)，
    #              检查 returncode 和文件大小，组装结果字典


def archive_minio_data(output_path: Path, data_dir: Path) -> dict[str, Any]:
    """把 MinIO 的数据目录打包成 tar.gz。

    MinIO 的文件在宿主机上是普通目录结构（docker-compose.yml 里挂的卷），
    所以直接打包目录就行，不用走 MinIO 的 API 一个个下载——
    那样既慢又可能漏掉元数据。

    打包前**必须确认 MinIO 没有正在写入的文件**，否则会打出半截文件。
    个人自用场景下，凌晨 3 点跑基本不会撞上，风险可以接受；
    要更严谨的话就在打包前后各算一次目录 MD5 对比。

    Args:
        output_path: 输出的 tar.gz 路径。
        data_dir: MinIO 数据目录，从 docker-compose.yml 的卷挂载路径来。

    Returns:
        dict: {"ok": bool, "path": str, "size_bytes": int, "error": str | None}
    """
    # TODO(human): 用 tarfile.open(output_path, "w:gz") 把 data_dir 整个 add 进去，
    #              目录不存在时返回 ok=False 而不是抛异常


def upload_to_oss(local_path: Path, remote_key: str) -> dict[str, Any]:
    """把备份文件上传到阿里云 OSS。

    两条路可选：
      a) `pip install oss2`，用官方 SDK（代码干净，多一个依赖）
      b) 调用 `ossutil` 命令行工具（不加依赖，但要先在 ECS 上装好并配好 AK）

    建议先用 b 跑通流程——因为迁移到本地电脑后还是得用命令行工具，
    而且 ossutil 天然支持断点续传和增量同步（`ossutil sync`），
    自己用 SDK 实现这两个功能要写不少代码。

    AK/SK 从环境变量读，**绝对不要写进代码或提交进 git**。
    需要在 .env 里加：OSS_ENDPOINT / OSS_BUCKET / OSS_ACCESS_KEY_ID /
    OSS_ACCESS_KEY_SECRET，同时记得更新 .env.example（只留键名不留值）。

    Args:
        local_path: 本地文件路径。
        remote_key: OSS 上的对象键，如 "backups/pg_20260915_030000.dump"。

    Returns:
        dict: {"ok": bool, "remote_key": str, "error": str | None}
    """
    # TODO(human): 读 OSS_* 环境变量，缺失则返回 ok=False 提示未配置；
    #              用 subprocess 调 ossutil cp（或 oss2 SDK）上传


def prune_old_backups(directory: Path, pattern: str, keep: int) -> list[str]:
    """删除本地过期备份，只保留最近 keep 份。

    因为文件名里的时间戳是 `YYYYMMDD_HHMMSS` 格式，按字典序排序
    就等于按时间排序，不需要解析日期或读文件 mtime（mtime 会被
    `cp`、`rsync` 等操作改掉，不可靠）。

    Args:
        directory: 备份目录。
        pattern: glob 模式，如 "pg_*.dump"。
        keep: 保留几份。

    Returns:
        list[str]: 被删掉的文件名列表，用于打日志。
    """
    # TODO(human): directory.glob(pattern) 取出全部，sorted() 后切掉最后 keep 个，
    #              其余 unlink()，收集被删的文件名返回


def run_backup(*, skip_oss: bool = False, skip_minio: bool = False) -> dict[str, Any]:
    """备份主流程。

    顺序：PG 导出 → MinIO 打包 → 上传 OSS → 清理本地旧备份。

    **某一步失败不应中止后面的步骤**。PG 导出失败了，MinIO 的备份
    照样有价值——有一半总比一份都没有强。所以每步都收集结果，
    最后统一判定整体成功与否。

    Args:
        skip_oss: 跳过上传，只在本地留档（第一次跑流程时用）。
        skip_minio: 跳过 MinIO 打包（它最大最慢，调试时可跳）。

    Returns:
        dict: {"ok": bool, "steps": [每步的结果字典], "pruned": [被清理的文件]}
    """
    # TODO(human): 确保 BACKUP_DIR 存在，依次执行各步并收集结果，
    #              ok = 所有未跳过的步骤都成功


def main() -> int:
    """命令行入口。

    退出码：0 = 全部成功，1 = 有步骤失败。
    cron 靠退出码决定要不要发告警邮件。

    Returns:
        int: 进程退出码。
    """
    # TODO(human): argparse 定义 --skip-oss / --skip-minio，配 logging，
    #              调 run_backup 并打印每步结果，按 ok 返回退出码


if __name__ == "__main__":
    sys.exit(main())
