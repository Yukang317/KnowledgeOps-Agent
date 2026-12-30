# 备份与恢复 Runbook（阶段 8.0c / 演练记录 2026-12-29）

> 配套脚本：`scripts/backup.py`、`scripts/rebuild_index.py`
> 一句话原则：**MinIO + PostgreSQL 是源数据，必须备份；Milvus 是派生数据，不备份，靠重建脚本重算。**
> 每个场景按「确认备份 → 制造/确认故障 → 恢复 → 验证」执行，关键命令与预期输出直接抄。

---

## 0. 备份（恢复的前提）

### 0.1 前置检查

```bash
cd /root/assistant/personal_assistant
docker ps --format '{{.Names}}\t{{.Status}}'   # 4 个容器 healthy：pa-etcd / pa-milvus / pa-postgres / pa-minio
ls -lh backups/                                 # 至少有 pg_*.dump 和 minio_*.tar.gz
```

### 0.2 生成本地备份（不上传 OSS）

```bash
uv run python scripts/backup.py --skip-oss
```

预期：
- `pg_dump: OK`、`minio_archive: OK`，退出码 0
- 新增 `backups/pg_YYYYMMDD_HHMMSS.dump`（2026-12-29 实测 245K）与 `backups/minio_YYYYMMDD_HHMMSS.tar.gz`（实测 12M，116 个文件）
- 本地只保留最近 3 份（`KEEP_LOCAL_COPIES=3`），旧文件自动清理

### 0.3 完整备份（含 OSS，2026-12-29 已配置并验证）

```bash
uv run python scripts/backup.py
```

OSS 环境（2026-12-29 已就绪）：
- bucket `assistant-20261229`，region `cn-hangzhou`（华东1·杭州），endpoint `https://oss-cn-hangzhou-internal.aliyuncs.com`（ECS 内网）；
- `.env` 已加 `OSS_ENDPOINT` / `OSS_BUCKET`；
- `ossutil` 2.1.0 已装在 `/usr/local/bin/ossutil`；AK/SK 只存在 `~/.ossutilconfig`（权限 600），不进 `.env`、不进 git；
- ⚠️ `ossutil config` 的 Endpoint 提示要填真实地址，填空或占位词会报 `lookup <bucket>.Endpoint: no such host`。

2026-12-29 实测：
- `uv run python scripts/backup.py` → `pg_dump: OK`、`minio_archive: OK`、`oss_upload:pg_20261229_200533.dump: OK`、`oss_upload:minio_20261229_200534.tar.gz: OK`，退出码 0；
- `ossutil ls oss://assistant-20261229/backups/` 看到 2 个对象（10,446,478B + 250,212B）；
- 从 OSS 下载两份到临时目录 MD5 对比与本地一致（`a1df6880…` / `82cac9e4…`）。

定时任务（已写入 root crontab 并启用，2026-12-29 用户确认改为每 3 天一次；cron 按“每月几号”算，月末到月初间隔可能是 1–2 天）：
```
0 3 */3 * * cd /root/assistant/personal_assistant && PATH=/usr/local/bin:/usr/bin:/bin .venv/bin/python scripts/backup.py >> logs/backup.log 2>&1
```
（`PATH` 显式包含 `/usr/local/bin`，cron 默认 PATH 不含它；`HOME=/root` 由 cron 自动提供，ossutil 靠它找 `~/.ossutilconfig`。）

> ⚠️ 打包完整性：`archive_minio_data()` 打包前后各算一次数据目录指纹（`snapshot_dir_md5`，相对路径 → 文件 MD5，跳过 MinIO 自己周期性刷新的 `.minio.sys/`）。两次不一致说明打包期间有写入 → 删除本次包、该步失败（不上传）、整体退出码 1，次日重试。

---

## 1. 场景 A：Milvus 向量库全丢（本次已真实演练）

### 1.1 制造灾难（删掉两个集合）

在 `personal_assistant/` 下执行一次脚本（临时脚本，跑完删掉）：

```python
# 需先补 sys.path 到项目根（直接跑 scripts/ 下脚本时 Python 找不到 rag/）
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from rag.config import Config
from pymilvus import MilvusClient

client = MilvusClient(
    uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
    db_name=Config.MILVUS_DB_NAME,   # 必须是 "personal_assistant"，不是 default 库
)
print("删除前集合:", client.list_collections())   # 预期 ['parent_chunks', 'child_chunks']（顺序可能不同）
for name in (Config.MILVUS_PARENT_COLLECTION, Config.MILVUS_CHILD_COLLECTION):
    client.drop_collection(name)
    print("已删除:", name)
print("删除后集合:", client.list_collections())   # 预期 []
```

2026-12-29 实测输出：

```
删除前集合:  ['parent_chunks', 'child_chunks']
已删除 parent_chunks
已删除 child_chunks
删除后集合: []
```

### 1.2 重建

```bash
uv run python scripts/rebuild_index.py --yes 2>&1 | tee logs/rebuild_$(date +%Y%m%d).log; echo "EXIT=${PIPESTATUS[0]}"
```

- `--yes` 跳过交互确认（cron 用）
- 先 `DocumentIndexer()` 初始化自动重建集合 schema + 索引（IVF_FLAT / IP / nlist=1024），再 `reset_collections()`，再逐篇重建
- 2026-12-29 实测：**67/67 成功，耗时 333.8s，EXIT=0**
- 2026-12-30 起：逐篇进度带 `父块/子块` 数并 `flush=True` 实时输出；`httpx` 日志调到 WARNING 不再刷屏（#28）
- 每篇重建成功后会把实际 `parent_count/child_count` 回写 PG `documents` 台账（#27）；回写失败计入 `ledger_failed` 并返回退出码 1
- **跑的过程中不要 Ctrl+C**，否则停在「删完了只建一半」的中间状态

### 1.3 验证（四条 + 问答）

1. **数量**（2026-12-29 实测）：
   - PG `documents` = 67
   - Milvus `parent_chunks` = 301、`child_chunks` = 1339、distinct `doc_path_name` = 67
   - PG 台账与 Milvus `doc_path_name` 双向无差集
   - `embedding_model` 全部 `BAAI/bge-m3`（旧孤儿 `test_rag_doc.txt` 和 2 条 `bge-large-zh-v1.5` 已消失）
   - 台账块数：`sum(parent_count)=301`、`sum(child_count)=1339`（2026-12-30 对账后与 Milvus 一致）
2. **索引参数**：`client.describe_index(col, "content_vector_index")` →
   `index_type='IVF_FLAT'`、`metric_type='IP'`、`nlist='1024'`、`state='Finished'`、`pending_index_rows=0`
3. **问答**：照 `app.py:467-507` 组装 `MilvusVectorStore` + `EmbeddingService` + `BM25Index.build_index`（从 Milvus 拉新 child_chunks）+ `VectorRetriever` + `RRFFusion(k=60)` + `RagService`，调 `svc.query("RAG 里父子分块的父块和子块大小、重叠分别是多少？")`：
   - 实测返回非空 answer（2048/128、512/64），`sources` 含 `docs/阶段5技术方案.md` 等知识库文档，`no_result` 无值，耗时 6966ms
   - 若检索为空会返回 `no_result: True`，说明不是真恢复成功
4. **台账对账**：
   ```bash
   uv run python scripts/reconcile_ledger.py --dry-run
   ```
   应输出「不一致 0 篇，PG 有但 Milvus 无 0 篇，Milvus 有但 PG 无 0 篇」

### 1.4 本次演练发现/踩坑（必看）

- **bug 修复**：`scripts/rebuild_index.py` 的 `rebuild_one` 原先调 `index_document(file_data, filename)` 没传 `object_key`，重建会按当天日期生成 `documents/2026/12/...` 新路径，与 PG 台账 `documents/2026/07/...` 对不上 → 已改为透传 `object_key=object_key`，测试 105/105。
- **台账块数会过期**（已修复）：重建脚本原先不写 PG，PG `documents.parent_count/child_count` 停在 2026-07 首次入库的 322/1553，与重建后 Milvus 实际 301/1339 对不上（58/67 篇有差异）。2026-12-30 #18 已改为重建成功后回写台账，并用 `scripts/reconcile_ledger.py` 修平历史 58 篇，当前两边合计均 301/1339、不一致 0 篇。
- **app 的 BM25 是启动时从 Milvus 建的**（`app.py:470-494`）：如果 1000 端口有 app 在跑，重建完必须重启 app 才会用新索引。本次演练时 1000 端口无监听。
- 旧数据：重建前 Milvus 多 1 篇孤儿 `documents/2026/06/test_rag_doc.txt`（PG 无记录）且 2 条 `bge-large-zh-v1.5` 旧向量；drop 集合 + 全量重建后已顺带清理。

---

## 2. 场景 B：PostgreSQL 恢复

`.env` 密码通过环境变量 `PGPASSWORD` 传给 `pg_restore`/`psql`，**不要写在命令行参数里**。

### 2.1 先验证备份可恢复（不碰生产库）

```bash
# 建临时库
PGPASSWORD=... psql -h 127.0.0.1 -p 15433 -U postgres -d postgres -c "DROP DATABASE IF EXISTS pa_restore_check"
PGPASSWORD=... psql -h 127.0.0.1 -p 15433 -U postgres -d postgres -c "CREATE DATABASE pa_restore_check"
# 恢复到临时库
PGPASSWORD=... pg_restore -h 127.0.0.1 -p 15433 -U postgres -d pa_restore_check --no-owner backups/pg_20261229_141905.dump
# 核对
PGPASSWORD=... psql -h 127.0.0.1 -p 15433 -U postgres -d pa_restore_check -Atc "SELECT count(*) FROM documents"   # 67
PGPASSWORD=... psql -h 127.0.0.1 -p 15433 -U postgres -d pa_restore_check -Atc "SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY 1"
# 清理
PGPASSWORD=... psql -h 127.0.0.1 -p 15433 -U postgres -d postgres -c "DROP DATABASE pa_restore_check"
```

2026-12-29 实测：9 张表齐全（`agent_tasks / checkpoint_blobs / checkpoint_migrations / checkpoint_writes / checkpoints / documents / llm_usage / messages / sessions`），`documents=67`，`agent_tasks=0`。

**已知无害报错**：`pg_restore` 返回码 1，stderr 有
`ERROR: unrecognized configuration parameter "transaction_timeout"` / `SET transaction_timeout = 0;` / `errors ignored on restore: 1`。
原因：本机 `pg_restore` 客户端版本新于 PostgreSQL 服务端，dump 里带了新参数的服务端设置；数据实际已恢复完整（documents=67）。看到这条可以忽略，但必须核对行数。

### 2.2 真恢复生产库（覆盖）

```bash
PGPASSWORD=... pg_restore -h 127.0.0.1 -p 15433 -U postgres -d personal_assistant \
  --clean --if-exists backups/pg_YYYYMMDD_HHMMSS.dump
```

注意：`--clean --if-exists` 会删旧对象再重建；恢复前确认 app 已停、无写入。

---

## 3. 场景 C：MinIO 原始文件恢复

压缩包内路径是 `minio/...`（`arcname=data_dir.name`），解压到 `data/` 目录（**不是** `/root/minio/`）：

```bash
# 先解压到临时目录核对
TMP=$(mktemp -d)
tar -xzf backups/minio_YYYYMMDD_HHMMSS.tar.gz -C "$TMP"
diff <(cd "$TMP/minio" && find . -type f -exec md5sum {} + | sort -k2) \
     <(cd data/minio && find . -type f -exec md5sum {} + | sort -k2) && echo "MD5 全部一致"
rm -rf "$TMP"

# 真恢复（覆盖）
tar -xzf backups/minio_YYYYMMDD_HHMMSS.tar.gz -C /root/assistant/personal_assistant/data/
```

2026-12-29 实测：解压后 `minio` 目录 116 个文件，与线上 `data/minio` 逐文件 MD5 全部一致。

---

## 4. 本次演练记录（2026-12-29）

| 项 | 结果 |
|------|------|
| 备份 | `pg_20261229_141905.dump` 245K + `minio_20261229_141906.tar.gz` 12M |
| PG 备份验证 | 临时库恢复 67 行 documents，9 张表齐全（有 1 条版本差异警告，见 2.1） |
| MinIO 备份验证 | 临时目录解压 116 文件 MD5 与线上一致 |
| 灾难 | drop `parent_chunks` + `child_chunks`，删除后集合 `[]` |
| 重建 | `uv run python scripts/rebuild_index.py --yes 2>&1 | tee logs/rebuild_20261229.log`，67/67 OK，333.8s，EXIT=0 |
| 验证 | 数量 67 / 301 / 1339、全 bge-m3；索引 IVF_FLAT/IP/nlist=1024 Finished；问答返回正确内容并引用 `docs/阶段5技术方案.md` 等，latency 6966ms |
| 遗留 | PG 台账 `parent_count/child_count` 未回写（322→301 / 1553→1339 差异）；OSS 上传与 cron 尚未配置（#17） |
