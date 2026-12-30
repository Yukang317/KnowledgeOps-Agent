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
import hashlib
import logging
import os
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

# 项目根目录（personal_assistant/）；直接跑 scripts/backup.py 时
# Python 只把 scripts/ 放进搜索路径，找不到 rag / db，所以手动补项目根
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

# 从项目根读 .env；不依赖当前工作目录
load_dotenv(ROOT / ".env")

from rag.config import Config

logger = logging.getLogger(__name__)

# ── 备份参数 ──────────────────────────────────────────────────────

# 本地备份落盘目录（项目根下的 backups/，已存在）
BACKUP_DIR: Path = ROOT / "backups"

# 本地保留最近几份，超出的删掉（省 ECS 磁盘）
KEEP_LOCAL_COPIES: int = 3

# OSS 上保留最近几份
KEEP_OSS_COPIES: int = 7

# pg_dump 超时（秒）。数据量不大，10 分钟足够；
# 设超时是为了避免 cron 任务卡死后越堆越多
PG_DUMP_TIMEOUT: int = 600

# 打包前后指纹校验时跳过的顶层目录。`.minio.sys/` 是 MinIO 自己的内部元数据
# （usage-cache / usage.json / bloomcycle 等），空闲时也会每十几分钟自动刷新，
# 算进指纹会在没写入时误报；业务对象目录（personal-assistant/、a-bucket/）都要校验
FINGERPRINT_SKIP_DIRS: tuple[str, ...] = (".minio.sys",)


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
    # 语法：strftime 按占位符把当前时间拼成字符串
    # 此刻值：2026-12-25 03:00:05 → "20261225_030005"
    # 为什么：没有冒号（对象存储 key 友好），且字典序排序 == 时间顺序
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 语法：f-string 拼接前缀 + 时间戳 + 扩展名
    # 此刻值例：prefix="pg", suffix="dump" → "pg_20261225_030005.dump"
    return f"{prefix}_{ts}.{suffix}"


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
    # 命令和参数拼成列表；此刻值例：
    # ["pg_dump", "-h", "127.0.0.1", "-p", "15433", "-U", "postgres", "-d", 
    #   "personal_assistant", "-Fc", "-f", ".../pg_xxx.dump"]
    cmd = [
        "pg_dump",
        "-h", str(Config.PG_HOST),
        "-p", str(Config.PG_PORT),
        "-U", Config.PG_USER,
        "-d", Config.PG_DATABASE,
        "-Fc",
        "-f", str(output_path),
    ]

    env = os.environ.copy()
    env["PGPASSWORD"] = Config.PG_PASSWORD or ""

    fail = {"ok": False, "path": str(output_path), "size_bytes": 0}

    try:
        # subprocess.run 执行外部命令；capture_output 捕获输出
        # （不要让 pg_dump 的输出直接刷到终端，而是存进 proc.stdout / proc.stderr），
        #   text=True 转字符串，
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=PG_DUMP_TIMEOUT
        )   # pg_dump 正常退出 returncode=0；连不上库 returncode 非 0
        if proc.returncode != 0:
            # 例：error="pg_dump: error: connection refused..."
            return {**fail, "error": proc.stderr.strip()[:500]}
        
        # 取字节数，例：size=1048560（10MB）
        size = output_path.stat().st_size if output_path.exists() else 0
        if size == 0:
            # 返回码 0 不代表备份有效：极端情况下会产出 0 字节空文件，必须单独拦
            return {**fail, "error": "pg_dump 返回成功但文件为空"}
        
        return {
            "ok": True,                 # 调用方 run_backup 用它判断这步是否成功、要不要上传
            "path": str(output_path),   # 上传 OSS 时要知道本地文件在哪（run_backup）
            "size_bytes": size,         # 能看到备份多大，也用于确认不是 0 字节空文件
            "error": None,              # 失败时打印原因给 main
        }
    except FileNotFoundError:
        #  服务器上没装 postgresql-client 时会走这里
        return {**fail, "error": "找不到 pg_dump 命令，请安装 postgresql-client"}
    except subprocess.TimeoutExpired:
        # 超过 PG_DUMP_TIMEOUT（600 秒）还没结束
        return {**fail, "error": f"pg_dump 超过 {PG_DUMP_TIMEOUT}s 未完成"}







def snapshot_dir_md5(data_dir: Path) -> dict[str, str]:
    """计算目录下数据文件的内容指纹：相对路径 → MD5 十六进制串。

    用于 `archive_minio_data()` 打包前后对比，判断打包期间是否有文件被改动。
    跳过顶层 `.minio.sys/`（MinIO 空闲时也会周期性刷新内部缓存，见
    `FINGERPRINT_SKIP_DIRS` 注释）；其余文件按内容逐块算 MD5。

    Args:
        data_dir: MinIO 宿主机数据目录。如：/root/assistant/personal_assistant/data/minio

    Returns:
        dict[str, str]: 例 {"personal-assistant/documents/2026/07/a.md": "d41d8cd..."}。
        目录为空时返回 {}。
    """
    fingerprint: dict[str, str] = {}
    # 语法：rglob("*") 递归列出目录下所有路径（文件 + 子目录），sorted 让结果顺序稳定
    # 此刻值：约 129 个文件里排除 .minio.sys 后约 118 个
    for path in sorted(data_dir.rglob("*")):
        # 语法：is_file() 过滤掉目录本身，只对文件算哈希
        if not path.is_file():
            continue
        # 语法：relative_to 得到相对 data_dir 的路径；parts 拆成各级目录名
        # 此刻值：例 rel.parts = ("personal-assistant", "documents", "2026", ...)
        # 为什么：用相对路径做 key，不依赖绝对路径；.minio.sys 在 rel.parts[0]
        rel = path.relative_to(data_dir)
        if rel.parts and rel.parts[0] in FINGERPRINT_SKIP_DIRS:
            continue            # 顶层目录在跳过名单里 -> 不算，例 .minio.sys/...

        # 语法：hashlib.md5() 分块喂数据，避免一次性读大文件占内存
        # 此刻值：MinIO 单个对象最大 50MB（MAX_FILE_SIZE），按 1MB 块读完（一块 1MB 喂给 md5，不一次性读进内存）
        digest = hashlib.md5()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        # 语法：as_posix() 统一用 "/" 分隔，Windows 上也能和 Linux 结果一致
        # 此刻值：例 "personal-assistant/documents/2026/07/a.md" → "5d41402a..."
        fingerprint[rel.as_posix()] = digest.hexdigest()
    return fingerprint


def archive_minio_data(output_path: Path, data_dir: Path) -> dict[str, Any]:
    """把 MinIO 的数据目录打包成 tar.gz，并在打包前后做内容指纹校验。

    MinIO 的文件在宿主机上是普通目录结构（docker-compose.yml 里挂的卷），
    所以直接打包目录就行，不用走 MinIO 的 API 一个个下载——
    那样既慢又可能漏掉元数据。

    打包前、打包后各算一次数据目录指纹（`snapshot_dir_md5`）；两次不一致
    说明打包期间有文件在写，包里可能有半截文件 → 删除本次输出并返回失败，
    避免坏包被上传或被误拿来恢复。

    Args:
        output_path: 输出的 tar.gz 路径。
        data_dir: MinIO 数据目录，从 docker-compose.yml 的卷挂载路径来。

    Returns:
        dict: {"ok": bool, "path": str, "size_bytes": int, "error": str | None}
    """
    # 语法：Path.exists() 判断目录/文件是否存在
    # 此刻值：data_dir=/root/assistant/personal_assistant/data/minio，存在 → 跳过这个分支
    # 为什么：目录不存在时返回失败结果，调用方好汇总，不能抛异常打断整轮备份
    if not data_dir.exists():
        return {
            "ok": False, "path": str(output_path), "size_bytes": 0,
            "error": f"MinIO 数据目录不存在: {data_dir}",
        }

    try:
        # 语法：先取一份「打包前」指纹，字典形式 {相对路径: md5}
        # 此刻值：约 118 个业务文件（排除 .minio.sys）
        # 为什么：打包结束后再取一次，两份对比才能发现打包期间有文件被写
        before = snapshot_dir_md5(data_dir)

        # 语法：tarfile.open(路径, "w:gz") 打开一个「写入模式 + gzip 压缩」的 tar 归档文件；with 退出时自动关闭并刷完数据
        # 此刻值：output_path = backups/minio_20261229_200904.tar.gz；返回的 tar 是 TarFile 对象（写归档用的句柄）
        # "w:gz"：w=写，gz=用 gzip 压缩（15MB 目录 → 约 10MB 的包）；恢复时 tar -xzf 能直接解回目录树
        # 为什么：直接打包宿主机挂载目录，不走 MinIO API，避免逐个下载慢和漏元数据
        with tarfile.open(output_path, "w:gz") as tar:
            # 语法：tar.add(源目录, arcname=包内名字) 把整个目录连同所有子目录、文件递归写进归档
            # 此刻值：data_dir=/root/assistant/personal_assistant/data/minio，data_dir.name="minio" → 包内路径写成 "minio/..."
            # 为什么：不传 arcname 会把 "/root/..." 绝对路径写进包里，解压时容易还原到错误位置
            tar.add(data_dir, arcname=data_dir.name)

        # 语法：再取一次「打包后」指纹，逐路径比较内容 MD5
        # 此刻值：正常时 after == before（同一批 118 个文件、同样 MD5）
        # 为什么：key 新增/删除/内容变化都会体现在 dict 不相等上
        after = snapshot_dir_md5(data_dir)  # 打包后的指纹；正常时 after == before
        if after != before:
            # 语法：集合并集里挑出两次 MD5 不同的路径（含新增、删除）
            # 此刻值：例 ["personal-assistant/documents/2026/12/新文件.md"]
            # 新增/删除/内容变了的相对路径列表
            changed = sorted(
                p for p in set(before) | set(after)
                if before.get(p) != after.get(p)
            )
            # 语法：missing_ok=True 文件已不存在也不报错
            # 为什么：变化中被打的包不可信，删掉它，免得被 prune 保留或误恢复
            output_path.unlink(missing_ok=True)
            return {
                "ok": False, "path": str(output_path), "size_bytes": 0,
                # 只列前 5 个路径，防止日志被大量变更刷屏
                "error": f"打包期间 MinIO 数据发生变化（{len(changed)} 个文件），"
                         f"已丢弃本次包: {', '.join(changed[:5])}",
            }

        # 语法：stat().st_size 取文件字节数
        # 此刻值：例 11566427（2026-12-29 实测约 12MB）
        # 为什么：把大小回传，main 打印时能直观确认不是 0 字节空包
        size = output_path.stat().st_size
        return {"ok": True, "path": str(output_path), "size_bytes": size, "error": None}

    except Exception as exc:
        # 语法：接住打包过程中的任何异常（磁盘满、权限不足等）
        # 此刻值：exc = PermissionError("...") → str(exc) 进 error 字段
        # 为什么：和 dump_postgres 一样不往外抛，让 MinIO 失败不影响其他步骤
        # 半截输出文件同样删掉，避免残留不完整包（文件不存在时 missing_ok 忽略）
        output_path.unlink(missing_ok=True)
        return {"ok": False, "path": str(output_path), "size_bytes": 0, "error": str(exc)}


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
    # 此刻值：本机目前两个都没配 → None / None
    # 为什么：缺配置时提前返回失败，避免 ossutil 打一堆看不懂的报错
    bucket = os.getenv("OSS_BUCKET")
    endpoint = os.getenv("OSS_ENDPOINT")

    if not bucket or not endpoint:
        return {
            "ok": False, "remote_key": remote_key,
            "error": "OSS_BUCKET / OSS_ENDPOINT 未配置，跳过上传",
        }

    # 语法：命令参数拼成字符串列表
    # 此刻值：["ossutil", "cp", "backups/pg_xxx.dump", "oss://my-bucket/backups/pg_xxx.dump", "-f"]
    # 为什么：-f 覆盖同名对象不询问；AK/SK 在 ossutil 自己的配置文件里，不经过这里
    cmd = ["ossutil", "cp", str(local_path), f"oss://{bucket}/{remote_key}", "-f"]

    try:
        # 语法：subprocess.run 执行外部命令，capture_output 捕获（抓取并输出） stdout/stderr（标准输出和error）
        # 此刻值：成功时 returncode=0；文件不存在时 FileNotFoundError
        # 为什么：加超时防止网络卡死导致 cron 任务越堆越多
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=PG_DUMP_TIMEOUT)
        if proc.returncode != 0:
            # 语法：stderr.strip()[:500] 去空白并只保留前 500 字符
            # 此刻值：例 "Error: invalid bucket..."；截断防止错误信息太长
            # 为什么：ossutil 的失败原因在 stderr 里，返回给 main 打印
            return {"ok": False, "remote_key": remote_key, "error": proc.stderr.strip()[:500]}
        return {"ok": True, "remote_key": remote_key, "error": None}

    except FileNotFoundError:
        # 此刻值：本机没装 ossutil → 走这里
        # 为什么：给明确提示，不是崩溃的 traceback
        return {"ok": False, "remote_key": remote_key, "error": "找不到 ossutil 命令"}
    except subprocess.TimeoutExpired:
        # 此刻值：网络卡住超过 600s → 走这里
        return {"ok": False, "remote_key": remote_key, "error": "上传超时"}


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
    # glob(通配符) 找出匹配的文件。
    files = sorted(directory.glob(pattern))

    stale = files[:-keep] if keep > 0 else files

    removed = []
    for f in stale:
        try:
            # unlink()删除单个文件，并记下文件名
            f.unlink()
            removed.append(f.name)
        except OSError as exc:
            # 万一某个文件删不掉（权限/被占用），记警告跳过，不中断清理
            logger.warning("删除旧备份失败 %s: %s", f, exc)
    
    return removed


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
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)   # Path("/root/assistant/personal_assistant/backups") 
    steps: list[dict[str, Any]] = []

    # PG 导出；此刻值例：产出 backups/pg_20261225_030005.dump
    pg_result= dump_postgres(BACKUP_DIR / make_backup_name("pg", "dump"))
    pg_result["step"] = "pg_dump"
    steps.append(pg_result)     # 值例：[pg_result]（长度 1）

    if not skip_minio:
        # 值例：/root/assistant/personal_assistant/data/minio
        minio_dir = Path(os.getenv("MINIO_DATA_DIR", str(ROOT / "data" / "minio")))
        m = archive_minio_data(BACKUP_DIR / make_backup_name("minio", "tar.gz"), minio_dir)
        m["step"] = "minio_archive"     # [pg_result, m]（长度 2）
        steps.append(m) 

    # 此时 steps = [pg结果, minio结果]。

    if not skip_oss:
        # list(steps) 先拷一份再遍历，防止追加结果后遍历原列表导致无限循环，副本一直不变。
        # s 第 1 轮是 pg_result 那个字典；第 2 轮是 m 那个字典
        for s in list(steps):
            if not s.get("ok"):
                # 失败步骤没有有效文件，跳过上传.例：PG 失败但 MinIO 成功 → 只传 MinIO）
                continue
            local = Path(s["path"])     # 第一轮是 pg；第二轮是 minio
            up = upload_to_oss(local, f"backups/{local.name}")
            up["step"] = f"oss_upload:{local.name}"
            steps.append(up)            # 第一轮给原step追加pg结果即up1，第二轮遍历副本的minio结果，追加 up2
    
    # 清理本地旧备份：pg 和 minio 两种模式各保留最近 KEEP_LOCAL_COPIES=3 份
    # 值例：["pg_20261220_030000.dump", "minio_20261220_030000.tar.gz"]   
    pruned = prune_old_backups(BACKUP_DIR, "pg_*.dump", KEEP_LOCAL_COPIES)
    pruned += prune_old_backups(BACKUP_DIR, "minio_*.tar.gz", KEEP_LOCAL_COPIES)

    # all() 要求列表里每个元素都为真才返回 True。
    # 值例：4 步全 ok → True；任意一步失败 → False（main 据此返回退出码 1）
    return {
        "ok": all(s.get("ok") for s in steps),
        "steps": steps,
        "pruned": pruned,
    }





def main() -> int:
    """命令行入口。

    退出码：0 = 全部成功，1 = 有步骤失败。
    cron 靠退出码决定要不要发告警邮件。

    Returns:
        int: 进程退出码。
    """
    # 语法：argparse 解析命令行参数
    parser = argparse.ArgumentParser(description="PG + MinIO 备份到 OSS")
    # store_true：传了就是 True；此刻值：先本地验证时传 --skip-oss → True
    parser.add_argument("--skip-oss", action="store_true", help="只在本地留档，不上传")
    parser.add_argument("--skip-minio", action="store_true", help="跳过 MinIO 打包")
    args = parser.parse_args()

    # 语法：配置日志；此刻值例「2026-12-25 03:00:05 [INFO] __main__: ...」
    # 为什么：cron 重定向到 logs/backup.log 后，靠时间戳定位哪天的备份
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 跑主流程；每步结果都在 result["steps"] 里
    result = run_backup(skip_oss=args.skip_oss, skip_minio=args.skip_minio)
    # result = {
    #   "ok": True,
    #   "steps": [
    #       {
    #           "ok": True,
    #           "path": "/root/assistant/personal_assistant/backups/pg_20261225_135910.dump",
    #           "size_bytes": 108000,   # 实际约 106K
    #           "error": None,
    #           "step": "pg_dump",
    #       },
    #   ……
    # }


    # 语法：遍历每步结果打印 OK / FAIL 和错误信息
    # 此刻值例：「pg_dump: OK」「minio_archive: OK」「oss_upload:pg_xxx.dump: FAIL」+ 错误
    # s 即 steps[……]
    for s in result["steps"]:
        mark = "OK" if s.get("ok") else "FAIL"
        print(f"  {s.get('step')}: {mark}  {s.get('error') or ''}")
    if result["pruned"]:
        print(f"  已清理本地旧备份 {len(result['pruned'])} 份")

    # 退出码 0 全成功 / 1 有步骤失败；cron 靠它决定要不要告警
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
