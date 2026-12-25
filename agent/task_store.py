"""agent_tasks 任务表 — 阶段 8.1 灌库任务协议。

为什么要有这张表：
  灌库任务会中途停下来等确认（HITL），期间服务可能重启；
  任务状态、提案、切分摘要、确认结果必须落在 PG 里，不能只放在内存。
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Optional

from db import _get_conn

logger = logging.getLogger(__name__)

# 任务状态常量（写入 agent_tasks.status）
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_WAITING_CONFIRM_1 = "waiting_confirm_1"
STATUS_APPLYING = "applying"
STATUS_WAITING_CONFIRM_2 = "waiting_confirm_2"
STATUS_COMMITTING = "committing"
STATUS_VERIFYING = "verifying"
STATUS_SUCCEEDED = "succeeded"
STATUS_DISCARDED = "discarded"
STATUS_FAILED = "failed"

_TASK_COLUMNS = (
    "task_id, job_id, agent, filename, object_key, file_md5, "
    "status, current_node, payload, error, created_at, updated_at"
)


def ensure_agent_tasks_table() -> None:
    """创建 agent_tasks 表（不存在时）。幂等。"""
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    task_id      TEXT PRIMARY KEY,
                    job_id       TEXT NOT NULL,
                    agent        TEXT NOT NULL DEFAULT 'ingest',
                    filename     TEXT NOT NULL,
                    object_key   TEXT NOT NULL,
                    file_md5     TEXT NOT NULL DEFAULT '',
                    status       TEXT NOT NULL DEFAULT 'pending',
                    current_node TEXT,
                    payload      JSONB NOT NULL DEFAULT '{}'::jsonb,
                    error        TEXT,
                    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_tasks_status ON agent_tasks (status)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_tasks_created_at ON agent_tasks (created_at)"
            )
        conn.commit()
    finally:
        conn.close()


def new_task_id(filename: str = "") -> str:
    """生成任务 ID（UUID5）。

    一次上传生成一次，之后作为 LangGraph thread_id 和日志 job_id 复用。
    表单里的文件名 + 随机盐 → 稳定 UUID5 字符串。
    """
    seed = f"ingest:{filename}:{uuid.uuid4().hex}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def _decode_payload(payload: Any) -> dict[str, Any]:
    """psycopg2 读 JSONB 可能直接给 dict，也可能是 JSON 字符串，统一成 dict。"""
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            value = json.loads(payload)
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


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
        "payload": _decode_payload(row[8]),
        "error": row[9],
        "created_at": str(row[10]),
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
    """插入一条 pending 任务，返回任务 dict。"""
    job_id = job_id or task_id
    payload_json = json.dumps(payload or {}, ensure_ascii=False)
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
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
                    STATUS_PENDING,
                    payload_json,
                ),
            )
            row = cur.fetchone()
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
                (task_id,),
            )
            row = cur.fetchone()
        return _row_to_dict(row) if row else None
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
    sets: list[str] = []
    params: list[Any] = []

    if status is not None:
        sets.append("status = %s")
        params.append(status)
    if current_node is not None:
        sets.append("current_node = %s")
        params.append(current_node)
    if payload_patch is not None:
        sets.append("payload = payload || %s::jsonb")
        params.append(json.dumps(payload_patch, ensure_ascii=False))
    if error is not None:
        sets.append("error = %s")
        params.append(error)

    if not sets:
        return get_task(task_id)

    sets.append("updated_at = CURRENT_TIMESTAMP")
    params.append(task_id)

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
