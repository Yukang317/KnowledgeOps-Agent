"""为 LangGraph Studio 走查切片 1 准备一条种子任务（阶段 8.1）。

用途（只做“图外前置”，不跑图）：
  1. 生成一份小示例 Markdown；
  2. 调 nodes.prepare_upload：
     - 校验文件，算 file_md5 / object_key / staging_key；
     - 把原文写入 MinIO 临时区 staging/<uuid>/<文件名>；
     - 在 PG agent_tasks 插入一行 status=pending；
  3. 把 Studio 需要的初始 state（9 个字段）打印到 stdout，并保存到 /tmp/studio_seed.json。

它不做什么：
  - 不运行图（不调 run_ingest_graph / graph.invoke）；
  - 不写最终三存储（MinIO 最终路径 / Milvus / PG documents / BM25）。

用法（先跑本脚本，等它退出；再另开终端跑 langgraph dev）：
  cd /root/assistant/personal_assistant
  uv run python scripts/studio_seed_task.py
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 语法：从 scripts/ 直接运行脚本时 sys.path[0] 是 scripts/；把项目根插进去才能 import agent/db
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_initial_state(task: dict) -> dict:
    """把 prepare_upload 返回的任务 dict 组装成 LangGraph 图的 9 个初始 state 字段。

    字段和 nodes.run_ingest_graph 首次运行构造的 initial 对齐，
    这样 Studio 从 START 进 intake 时不会缺字段。
    """
    # create_task 返回的 task 把 JSONB payload 解成了 dict：里面含 file_size/file_type/staging_key
    payload = task.get("payload") or {}
    return {
        "task_id": task["task_id"],          # 任务主键；节点写 agent_tasks 时用这个 id
        "job_id": task["job_id"],            # 日志上下文 id；此刻等于 task_id
        "filename": task["filename"],        # 原始文件名，如 studio_demo_ab12cd.md
        "object_key": task["object_key"],    # 最终入库路径 documents/YYYY/MM/文件名（commit 才写）
        "staging_key": payload["staging_key"],  # MinIO 临时区路径，intake/analyze 会读它
        "file_md5": task["file_md5"],        # 上传原始字节的 MD5
        "file_type": payload["file_type"],   # 扩展名，如 ".md"
        "file_size": int(payload["file_size"]),  # 上传字节数
        "progress": [],                      # 新任务还没有进度记录
    }


def main() -> None:
    """准备种子任务、输出 Studio 初始 state JSON，并保存到 /tmp/studio_seed.json。"""
    # 延迟 import：只有真正运行时才加载项目重依赖（约 30 秒），模块导入/语法检查不受影响
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")       # 加载 PG/MinIO/LLM 等环境变量
    from agent.subgraphs.ingest import nodes

    suffix = uuid.uuid4().hex[:6]            # 随机后缀，避免多次运行互相撞文件名
    filename = f"studio_demo_{suffix}.md"
    content = (
        f"# Studio 走查文档\n\n"
        f"标记词：琥珀风铃-{suffix}\n\n"
        f"用于验证 langgraph dev 本地 Studio 运行切片 1 图。\n"
    )
    # 这一步就是 prepare_upload：写 MinIO staging + PG agent_tasks(pending)；不碰最终三存储
    task = nodes.prepare_upload(content.encode("utf-8"), filename)
    initial_state = build_initial_state(task)

    # stdout 只输出纯 JSON，方便整段复制进 Studio 的 Input；提示信息放 stderr
    seed_path = Path("/tmp/studio_seed.json")
    seed_path.write_text(
        json.dumps(initial_state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[seed] task_id={task['task_id']}", file=sys.stderr)
    print(f"[seed] object_key={task['object_key']}", file=sys.stderr)
    print(f"[seed] 已保存 JSON 到 {seed_path}", file=sys.stderr)
    print(json.dumps(initial_state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
