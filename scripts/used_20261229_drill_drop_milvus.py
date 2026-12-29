"""2026-12-29 #16 恢复演练已执行的一次性脚本：drop Milvus 两个集合（parent_chunks / child_chunks）。

⚠️ 破坏性操作：不要再随手运行；重跑会再次清空向量库（之后需跑 scripts/rebuild_index.py --yes 重建）。
流程与结果见 docs/runbook.md「场景 A」。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # /root/assistant/personal_assistant
if str(ROOT) not in sys.path:
    # 插到最前面，优先从项目根找模块
    sys.path.insert(0, str(ROOT))


from dotenv import load_dotenv
# 读 .env 里的 Milvus 地址和库名；此刻值：MILVUS_HOST=127.0.0.1、PORT=19530、DB=personal_assistant
load_dotenv(".env")


# 复用项目配置，避免手敲库名写错 
from rag.config import Config   
from pymilvus import MilvusClient

client = MilvusClient(
    uri=f"http://{Config.MILVUS_HOST}:{Config.MILVUS_PORT}",
    db_name=Config.MILVUS_DB_NAME,      # 此刻值："personal_assistant"；集合建在这个库里，连 default 库看不到
)

# list_collections() 返回当前库的集合名列表。此刻值（预期）：['child_chunks', 'parent_chunks']
print("删除前集合: ", client.list_collections())

# drop_collection(集合名) 删除整个集合（数据 + schema + 索引）
# 两个集合名分别来自 Config，= "parent_chunks" 和 "child_chunks"
# 这就是演练的「灾难」——模拟 Milvus 向量索引全部丢失
for name in (Config.MILVUS_PARENT_COLLECTION, Config.MILVUS_CHILD_COLLECTION):
    client.drop_collection(name)
    print("已删除", name)

# 再列一次确认
# 此刻值（预期）：[] -- 两个集合都没了
print("删除后集合:", client.list_collections())
