"""agent_tasks 任务表 — 阶段 8.1 灌库任务协议。

为什么要有这张表：
  灌库任务会中途停下来等确认（HITL），期间服务可能重启；
  任务状态、提案、切分摘要、确认结果必须落在 PG 里，不能只放在内存。
  页面/SSE 读的也是这张表；LangGraph 检查点另存在 PostgresSaver，不和这张表混用。
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Optional

from db import _get_conn

logger = logging.getLogger(__name__)

# 任务状态常量（写入 agent_tasks.status）
STATUS_PENDING = "pending"                 # 刚建任务，后台线程还没开始跑
STATUS_RUNNING = "running"                 # intake/analyze/propose 正在跑
STATUS_WAITING_CONFIRM_1 = "waiting_confirm_1"   # hitl_1 挂起等第一次人工确认
STATUS_APPLYING = "applying"               # apply 正在重新解析+切分摘要
STATUS_WAITING_CONFIRM_2 = "waiting_confirm_2"   # hitl_2 挂起等第二次人工确认
STATUS_COMMITTING = "committing"           # commit 正在写最终三存储
STATUS_VERIFYING = "verifying"             # verify 正在核对
STATUS_SUCCEEDED = "succeeded"             # 终态：验证通过
STATUS_DISCARDED = "discarded"             # 终态：人工放弃或 cleanup
STATUS_FAILED = "failed"                   # 终态：任意节点失败
STATUS_SKIPPED = "skipped"                 # 终态：切片 2 内容重复，跳过入库（不调 LLM、不进 HITL）

_TASK_COLUMNS = (
    "task_id, job_id, agent, filename, object_key, file_md5, "
    "status, current_node, payload, error, created_at, updated_at"
)


def ensure_agent_tasks_table() -> None:
    """创建 agent_tasks 表（不存在时）。幂等。

    关于 payload :
        payload 是任务行上的“业务背包”，放“节点产生的业务数据”。
        JSONB = PG 的 JSON 二进制列，可以存嵌套字典/列表;
        payload 初始为 '{}'; 后面各节点往里面加 analysis/proposal/staging/progress 等
    """
    conn = _get_conn()                  # 从 db.py 拿 PG 连接
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    task_id      TEXT PRIMARY KEY,              -- 任务主键 = thread_id = job_id 来源
                    job_id       TEXT NOT NULL,                 -- 日志上下文 id
                    agent        TEXT NOT NULL DEFAULT 'ingest',-- 哪个智能体（当前只有 ingest）
                    filename     TEXT NOT NULL,                 -- 原始文件名
                    object_key   TEXT NOT NULL,                 -- 最终入库路径
                    file_md5     TEXT NOT NULL DEFAULT '',      -- 原始字节 MD5
                    status       TEXT NOT NULL DEFAULT 'pending',
                    current_node TEXT,                          -- 当前节点名，给页面看
                    payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                    error        TEXT,                          -- 失败原因
                    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # 状态索引：按状态筛选等待确认任务用
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_tasks_status ON agent_tasks (status)"
            )
            # 创建时间索引：任务列表按创建时间倒序查
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_tasks_created_at ON agent_tasks (created_at)"
            )
        conn.commit()                   # 建表/建索引显式提交
    finally:
        conn.close()                    # 无论成功失败都归还连接


def new_task_id(filename: str = "") -> str:
    """生成任务 ID（UUID5）。

    一次上传生成一次，之后作为 LangGraph thread_id 和日志 job_id 复用。
    表单里的文件名 + 随机盐 → 稳定 UUID5 字符串。
    """
    # 语法：uuid.uuid4().hex 是随机盐；拼进 seed 保证每次上传生成不同 task_id
    seed = f"ingest:{filename}:{uuid.uuid4().hex}"
    # 语法：uuid5(命名空间, 字符串) 是确定性的，同样 seed 得出同样 UUID
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def _decode_payload(payload: Any) -> dict[str, Any]:
    """psycopg2 读 JSONB 可能直接给 dict，也可能是 JSON 字符串，统一成 dict。"""
    if isinstance(payload, dict):       # 已经是 dict（有些驱动直接解码 JSONB）
        return payload
    if isinstance(payload, str):        # 是字符串 → 尝试 json.loads
        try:
            value = json.loads(payload)
            return value if isinstance(value, dict) else {}  # 不是 dict 就返回空 dict 兜底
        except json.JSONDecodeError:
            return {}
    return {}                           # None / 其他类型 → 空 dict，保证调用方拿到 dict


def _row_to_dict(row: tuple) -> dict[str, Any]:
    """把 SELECT 返回的一行转换成 API 使用的 dict。"""
    return {
        "task_id": row[0],
        "job_id": row[1],
        "agent": row[2],
        "filename": row[3],
        "object_key": row[4],
        "file_md5": row[5],
        "status": row[6],
        "current_node": row[7],
        "payload": _decode_payload(row[8]),  # JSONB 列统一解码成 dict
        "error": row[9],
        "created_at": str(row[10]),         # 时间转字符串，方便 JSON 返回
        "updated_at": str(row[11]),
    }


def create_task(
    task_id: str,
    filename: str,
    object_key: str,
    file_md5: str,
    *,
    job_id: Optional[str] = None,
    agent: str = "ingest",
    payload: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """插入一条 pending （待处理中、尚未完成）任务，返回任务 dict。"""
    job_id = job_id or task_id                  # 没传 job_id 就复用 task_id
    # JSONB 参数需要先序列化成 JSON 字符串，SQL 里再 ::jsonb 转换
    payload_json = json.dumps(payload or {}, ensure_ascii=False)
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # INSERT ... RETURNING 是“插一行并立刻返回刚插入的行”
            cur.execute(
                f"""
                INSERT INTO agent_tasks
                    (task_id, job_id, agent, filename, object_key, file_md5, status, payload)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                RETURNING {_TASK_COLUMNS}
                """,
                (
                    task_id,
                    job_id,
                    agent,
                    filename,
                    object_key,
                    file_md5,
                    STATUS_PENDING,     # status 固定为 STATUS_PENDING（值 "pending"）
                    payload_json,       # payload 序列化成 JSON 字符串再转 jsonb
                ),
            )
            row = cur.fetchone()        # RETURNING 返回的插入后整行
        conn.commit()
        return _row_to_dict(row)
    finally:
        conn.close()


def get_task(task_id: str) -> Optional[dict[str, Any]]:
    """按 task_id 查询任务；不存在返回 None。"""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {_TASK_COLUMNS} FROM agent_tasks WHERE task_id = %s",
                (task_id,),             # 参数化查询，避免 SQL 注入
            )
            row = cur.fetchone()
        return _row_to_dict(row) if row else None   # 查不到返回 None
    finally:
        conn.close()


def list_tasks(limit: int = 20) -> list[dict[str, Any]]:
    """最近的任务列表（按创建时间倒序）。"""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {_TASK_COLUMNS} FROM agent_tasks ORDER BY created_at DESC LIMIT %s",
                (limit,),
            )
            rows = cur.fetchall()
        return [_row_to_dict(row) for row in rows]
    finally:
        conn.close()


def update_task(
    task_id: str,
    *,
    status: Optional[str] = None,
    current_node: Optional[str] = None,
    payload_patch: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """更新任务字段；payload_patch 用 JSONB 的 || 做浅合并。"""
    sets: list[str] = []        # 动态拼 SQL 的 SET 子句片段
    params: list[Any] = []      # 对应 %s 的参数，顺序必须和 sets 一致

    # 动态拼 SQL 的 SET 子句，只有调用方传了的字段才更新。例：某节点调用 update_task(task_id, payload_patch={"progress": progress})
    # 为什么重要：同名 key 整个替换、没传的 key 保留；所以 progress 每次要传的完整的新列表
    if status is not None:
        sets.append("status = %s")
        params.append(status)
    if current_node is not None:
        sets.append("current_node = %s")
        params.append(current_node)
    if payload_patch is not None:
        # payload_patch 用的是 PG 的 JSONB 操作符 ||，含义是“顶层合并”
        sets.append("payload = payload || %s::jsonb")
        params.append(json.dumps(payload_patch, ensure_ascii=False))
    if error is not None:
        sets.append("error = %s")
        params.append(error)

    if not sets:                # 什么都没传 → 不执行 UPDATE，直接返回当前任务
        return get_task(task_id)

    sets.append("updated_at = CURRENT_TIMESTAMP")   # 每次更新都刷新更新时间
    params.append(task_id)      # 最后补 WHERE task_id = %s 的参数

    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE agent_tasks
                SET {", ".join(sets)}
                WHERE task_id = %s
                RETURNING {_TASK_COLUMNS}
                """,
                tuple(params),
            )
            row = cur.fetchone()
        conn.commit()
        return _row_to_dict(row) if row else None
    finally:
        conn.close()
