"""
db.py — 数据库抽象层（PostgreSQL）

封装所有数据库操作，替代之前的 sqlite3 直接调用。
所有函数签名与旧版 SQLite 版保持一致，方便 step23_rag.py 无缝切换。

连接参数从 rag.config.Config 读取，支持通过环境变量覆盖。

使用方式：
    from db import init_db, load_messages, save_message, ...
"""

import logging
import threading

import psycopg2
import psycopg2.extensions
import psycopg2.pool
from rag.config import Config

logger = logging.getLogger(__name__)

# ── 连接池参数（阶段 8.1 #19）────────────────────────────────────
# 池里最少保留 1 条连接、最多 10 条；单 worker + PG 默认 max_connections=100 足够
# 此刻值：最少 1，最多 10
_POOL_MIN_CONN = 1
_POOL_MAX_CONN = 10

# 进程内唯一的连接池对象；初始 None，第一次 _get_conn() 时才创建
_conn_pool = None
# 保护池的单次创建：FastAPI 同步路由跑在线程池里，多个线程可能同时首次调用
_pool_lock = threading.Lock()


def _connect_kwargs() -> dict:
    """把 Config 里的 PG_* 整理成 psycopg2.connect / ThreadedConnectionPool 共用的参数。"""
    # 此刻值例：{"host": "127.0.0.1", "port": "15433", "dbname": "personal_assistant",
    #            "user": "postgres", "password": "postgres"}
    return {
        "host": Config.PG_HOST,
        "port": Config.PG_PORT,
        "dbname": Config.PG_DATABASE,
        "user": Config.PG_USER,
        "password": Config.PG_PASSWORD,
    }


def _get_pool():
    """懒加载 psycopg2 连接池单例；建不起来（如 PG 没启动）返回 None。

    用 ThreadedConnectionPool 而不是 psycopg2.pool.SimpleConnectionPool：
    前者内部加了线程锁，多个线程同时 getconn/putconn 不会把连接分配乱。
    注意这是 psycopg2 的池，和 agent/checkpointer.py 里 psycopg3 的
    ConnectionPool 是两套，连接对象不能混用。
    """
    global _conn_pool
    # 快路径：已经建好就直接返回，不用抢锁
    if _conn_pool is not None:
        return _conn_pool
    # 同一时刻只让一个线程创建池
    with _pool_lock:
        # 等锁期间可能别的线程已经建好了，再查一次
        if _conn_pool is not None:
            return _conn_pool
        try:
            # min=1 max=10：池里最少保持 1 条连接，最多 10 条
            _conn_pool = psycopg2.pool.ThreadedConnectionPool(
                _POOL_MIN_CONN, _POOL_MAX_CONN, **_connect_kwargs()
            )
            # 连 PG ，建好 1 条物理连接放进池子
            logger.info("PG 连接池已创建：min=%s max=%s", _POOL_MIN_CONN, _POOL_MAX_CONN)
        except Exception as exc:
            # 建池失败不在这里抛：交给调用方退回直连，保持原来「连库时报错」的行为
            logger.warning("PG 连接池创建失败，后续走直连: %s", exc)
            _conn_pool = None
    return _conn_pool


class _PooledConnection:
    """池化连接的包装对象：把 conn.close() 改成「归还给连接池」。
    ========调用方 finally: conn.close() 实际调用的是这个包装的 close()========

    为什么包一层：db.py 以及 task_store、llm_usage、脚本里 20 多处都是
    `conn = _get_conn() ... finally: conn.close()`。直接返回池里的裸连接时，
    close() 会真的把物理连接关掉（下次复用就报错）。包一层后调用方一行不用改：
      - cursor() / commit() / rollback() 等通过 __getattr__ 原样转给真连接
      - close() 变成：有没提交的事务先回滚 → putconn 归还（坏连接丢弃）
    """

    def __init__(self, conn, pool):
        # 此刻值例：conn=池里借出的 psycopg2 连接，pool=ThreadedConnectionPool 对象
        self._conn = conn
        self._pool = pool
        # 防止调用方重复调用 close() 把同一条连接还两次（第一次归还后已经不在「已借出」表里）
        self._returned = False

    def __getattr__(self, name):
        # 只有访问包装对象上没有的属性时，转给里面的真连接，例如 cur=conn.cursor() / conn.commit()
        return getattr(self._conn, name)

    def close(self):
        """归还连接：先回滚未提交事务，再把连接放回池子。"""
        # 已经归还就直接返回，防止还两次
        if self._returned:
            return

        self._returned = True
        conn = self._conn
        pool = self._pool

        # conn.closed：psycopg2 的连接是否已断；0=正常，非 0=已关闭/损坏
        broken = bool(conn.closed)
        try:
            # 有些只读函数（如 list_sessions）执行完 SELECT 不 commit 就 close，
            # 此时连接还在事务里（status == STATUS_IN_TRANSACTION，数值 2）；
            # 必须先 rollback 再还给池，否则下一个借到的人会看到脏事务状态
            if not broken and conn.status == psycopg2.extensions.STATUS_IN_TRANSACTION:
                conn.rollback()
        
        except Exception as exc:
            # 回滚都失败说明连接已经不可用，标记 broken，归还时直接关闭丢弃
            logger.warning("连接回滚失败，丢弃该连接: %s", exc)
            broken = True

        try:
            # putconn(conn, close=broken)：close=True 时池子会真正关掉这条坏连接，colse=False 放回池子
            pool.putconn(conn, close=broken)
        except Exception as exc:
            # 池子本身异常（例如已被关闭）：兜底直接关闭物理连接，避免泄漏
            logger.warning("归还连接池失败，直接关闭: %s", exc)
            try:
                conn.close()    # 池子本身坏了，兜底直接关物理连接
            except Exception:
                pass


def _get_conn():
    """
    获取 PostgreSQL 连接。

    优先从连接池借一条已经建立好的连接（省去每次 TCP 握手 + 认证约 10-30ms），
    返回 _PooledConnection 包装：调用方照旧用 finally: conn.close()，
    包装的 close() 会归还连接而不是真断开。
    池建不起来或取连接失败时，退回每次新建直连（行为与旧版本一致）。
    """
    pool = _get_pool()
    if pool is None:
        # 回退：每次新建一条直连
        # 此刻效果：池创建失败（如 PG 没启动）→ 走原来的直连，连不上会正常抛异常
        return psycopg2.connect(**_connect_kwargs())

    try:
        conn = pool.getconn()  # 从池里拿一条已建好的连接；此刻值例：psycopg2 connection 对象
    except Exception as exc:
        # 池被占满或已关闭时，即借不到就退回直连，不让调用方直接失败
        logger.warning("从连接池取连接失败，退回直连: %s", exc)
        return psycopg2.connect(**_connect_kwargs())
    # 包一层再交给调用方
    return _PooledConnection(conn, pool)


# ═════════════════════════════════════════════════════════════════════════════
# 建表
# ═════════════════════════════════════════════════════════════════════════════


def init_db():
    """
    创建所有业务表（表不存在时才创建）。

    PG 与 SQLite 建表差异：
      - INTEGER PRIMARY KEY AUTOINCREMENT → SERIAL PRIMARY KEY
      - TEXT / TIMESTAMP 语法相同
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # sessions 表：记录每个会话的 ID 和自定义标题
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id   TEXT PRIMARY KEY,
                    custom_title TEXT,
                    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # messages 表：聊天消息记录
            cur.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id          SERIAL PRIMARY KEY,
                    session_id  TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # 为 session_id 建索引，加速按会话查询消息
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages (session_id)
            """)

            # documents 表：文档台账（RAG 摄入元数据）
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id           SERIAL PRIMARY KEY,
                    filename     TEXT NOT NULL,
                    file_type    TEXT NOT NULL,
                    file_size    INTEGER NOT NULL,
                    object_key   TEXT NOT NULL UNIQUE,
                    file_md5     TEXT NOT NULL,
                    content_hash TEXT NOT NULL DEFAULT '',
                    parent_count INTEGER DEFAULT 0,
                    child_count  INTEGER DEFAULT 0,
                    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # 切片 2 迁移：老库 documents 表没有 content_hash 列；IF NOT EXISTS 幂等
            cur.execute("""
                ALTER TABLE documents
                ADD COLUMN IF NOT EXISTS content_hash TEXT NOT NULL DEFAULT ''
            """)
            # 切片 2 并发兜底：在 documents 表的 content_hash 列上建一个唯一索引（索引表不能有两行相同）；
            # PG 部分索引条件（WHERE）：只有 “content_hash 不等于空字符串” 的行，才会被放进上面的索引表，故：
            # 切片2之前的旧数据（全是空串 ''）不进索引表，content_hash 非空的新行则进入
            cur.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_content_hash_unique
                ON documents (content_hash)
                WHERE content_hash <> ''
            """)
        conn.commit()
    finally:
        conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# 会话操作
# ═════════════════════════════════════════════════════════════════════════════


def create_session(session_id: str) -> str:
    """
    创建新会话，返回 session_id。

    旧版 SQLite 中 POST /sessions 不操作数据库（等第一条消息才写入），
    现在改为显式创建 sessions 记录，标题初始为空。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sessions (session_id) VALUES (%s)",
                (session_id,),
            )
        conn.commit()
        return session_id
    finally:
        conn.close()


def list_sessions() -> list:
    """
    列出所有会话，按最近活动时间倒序。

    返回每个会话的 session_id、标题、消息数、最后更新时间。
    标题优先级：custom_title（用户手动设置）> 首条用户消息 > "新会话"。

    返回 list[dict]，调用方自行构建 Pydantic 模型。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    s.session_id,
                    COALESCE(
                        s.custom_title,
                        (SELECT m.content
                         FROM messages m
                         WHERE m.session_id = s.session_id AND m.role = 'user'
                         ORDER BY m.id LIMIT 1),
                        '新会话'
                    ) AS title,
                    COUNT(m.id) AS msg_count,
                    COALESCE(MAX(m.created_at), s.created_at) AS updated_at
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                GROUP BY s.session_id, s.custom_title, s.created_at
                ORDER BY updated_at DESC
            """)
            rows = cur.fetchall()
        return [
            {
                "session_id": row[0],
                "title": row[1],
                "message_count": row[2],
                "updated_at": row[3],
            }
            for row in rows
        ]
    finally:
        conn.close()


def rename_session(session_id: str, custom_title: str) -> bool:
    """
    设置会话的自定义标题。

    返回是否成功（session_id 存在时返回 True）。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE sessions SET custom_title = %s WHERE session_id = %s",
                (custom_title, session_id),
            )
            updated = cur.rowcount > 0
        conn.commit()
        return updated
    finally:
        conn.close()


def delete_session(session_id: str):
    """
    删除指定会话及其所有消息。

    先删 messages（子表），再删 sessions（主表）。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM messages WHERE session_id = %s", (session_id,))
            cur.execute("DELETE FROM sessions WHERE session_id = %s", (session_id,))
        conn.commit()
    finally:
        conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# 消息操作
# ═════════════════════════════════════════════════════════════════════════════


def load_messages(session_id: str) -> list[dict]:
    """
    读取指定会话的全部历史消息（不含时间戳，供 LLM 上下文使用）。

    返回 [{"role": "user", "content": "..."}, ...]
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages WHERE session_id = %s ORDER BY id",
                (session_id,),
            )
            rows = cur.fetchall()
        return [{"role": row[0], "content": row[1]} for row in rows]
    finally:
        conn.close()


def save_message(session_id: str, role: str, content: str):
    """
    写入一条消息，同时确保 sessions 表有对应记录。

    如果 session_id 在 sessions 表中不存在（比如旧数据），自动补建。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # 确保 session 记录存在（幂等：已有则忽略）
            cur.execute(
                "INSERT INTO sessions (session_id) VALUES (%s) ON CONFLICT (session_id) DO NOTHING",
                (session_id,),
            )
            cur.execute(
                "INSERT INTO messages (session_id, role, content) VALUES (%s, %s, %s)",
                (session_id, role, content),
            )
        conn.commit()
    finally:
        conn.close()


def load_messages_with_time(session_id: str) -> list[dict]:
    """
    读取指定会话的全部历史消息（含时间戳，供前端展示用）。

    返回 [{"role": "user", "content": "...", "created_at": "..."}, ...]
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content, created_at FROM messages WHERE session_id = %s ORDER BY id",
                (session_id,),
            )
            rows = cur.fetchall()
        return [
            {"role": row[0], "content": row[1], "created_at": str(row[2])}
            for row in rows
        ]
    finally:
        conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# 文档操作
# ═════════════════════════════════════════════════════════════════════════════


_DOCUMENT_COLUMNS = (
    "id, filename, file_type, file_size, object_key, file_md5, content_hash, "
    "parent_count, child_count, created_at"
)


def _document_row_to_dict(row: tuple) -> dict:
    """把 documents 表的一行按 _DOCUMENT_COLUMNS 顺序转成 API/节点使用的 dict。"""
    return {
        "id": row[0],
        "filename": row[1],
        "file_type": row[2],
        "file_size": row[3],
        "object_key": row[4],
        "file_md5": row[5],
        "content_hash": row[6],         # 切片 2 新增：解析后纯文本的 SHA-256（旧数据为空串）
        "parent_count": row[7],
        "child_count": row[8],
        "created_at": str(row[9]),
    }


def save_document(
    filename: str,
    file_type: str,
    file_size: int,
    object_key: str,
    file_md5: str,
    parent_count: int,
    child_count: int,
    content_hash: str = "",
) -> int:
    """
    写入一条文档记录，返回自增 ID。

    PG 中使用 RETURNING id 获取自增主键（替代 SQLite 的 cursor.lastrowid）。
    使用 UPSERT：同名文件内容更新（indexer 走 updated 分支）时 object_key
    已存在，直接 INSERT 会撞 UNIQUE 约束让整个上传接口 500，所以这里改成
    冲突时更新元数据。
    content_hash 带默认值 ""：旧 /api/upload 路径不改调用也能跑，空串不参与去重。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents
                    (filename, file_type, file_size, object_key, file_md5,
                     content_hash, parent_count, child_count)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (object_key) DO UPDATE SET
                    filename     = EXCLUDED.filename,
                    file_type    = EXCLUDED.file_type,
                    file_size    = EXCLUDED.file_size,
                    file_md5     = EXCLUDED.file_md5,
                    content_hash = EXCLUDED.content_hash,
                    parent_count = EXCLUDED.parent_count,
                    child_count  = EXCLUDED.child_count,
                    created_at   = CURRENT_TIMESTAMP
                RETURNING id
                """,
                (filename, file_type, file_size, object_key, file_md5,
                 content_hash, parent_count, child_count),
            )
            doc_id = cur.fetchone()[0]
        conn.commit()
        return doc_id
    finally:
        conn.close()


def update_document_chunk_counts(object_key: str, parent_count: int, child_count: int) -> int:
    """把某篇文档台账上的父子块数改写为 Milvus 里的实际数量。

    用途：rebuild_index.py 重建 / 对账脚本修完 Milvus 后回写 PG，
    避免台账停留在旧切法记录的块数、与实际向量块数不一致。

    Args:
        object_key: MinIO 对象路径，例 "documents/2026/07/docs/阶段7技术方案.md"。
        parent_count: 实际父块数，例 4。
        child_count: 实际子块数，例 16。

    Returns:
        受影响行数：1 表示更新成功，0 表示 documents 里没有这个 object_key。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # %s 占位符由下方参数元组绑定；object_key 有 UNIQUE 约束，最多命中 1 行
            cur.execute(
                """
                UPDATE documents
                SET parent_count = %s, child_count = %s
                WHERE object_key = %s
                """,
                (parent_count, child_count, object_key),
            )
            affected = cur.rowcount
        conn.commit()
        return affected
    finally:
        conn.close()


def list_documents() -> list[dict]:
    """
    列出所有已索引文档，按创建时间倒序。

    返回 list[dict]，调用方自行构建 Pydantic 模型。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT {_DOCUMENT_COLUMNS}
                FROM documents
                ORDER BY created_at DESC
            """)
            rows = cur.fetchall()
        return [_document_row_to_dict(row) for row in rows]
    finally:
        conn.close()


def get_latest_document_by_content_hash(content_hash: str) -> dict | None:
    """按 content_hash 查最新一条文档台账；没有返回 None。

    切片 2 去重第 1 优先级：同一份解析后内容（不限文件名）已在库里。
    content_hash 为空串直接返回 None（旧文档不回填，不参与去重）。
    同 hash 理论上唯一；这里仍按 created_at 倒序取一条，兼容唯一索引建立前的历史数据。
    """
    if not content_hash:
        return None
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            # AND content_hash <> '' 保证即使历史行有空串，也不会被当作「找到重复内容」
            cur.execute(
                f"""
                SELECT {_DOCUMENT_COLUMNS}
                FROM documents
                WHERE content_hash = %s AND content_hash <> ''
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (content_hash,),
            )
            row = cur.fetchone()
        return _document_row_to_dict(row) if row else None
    finally:
        conn.close()


def get_latest_document_by_filename(filename: str) -> dict | None:
    """按 filename 精确匹配最新一条文档台账；没有返回 None。

    切片 2 同名 upsert 第 2 优先级：filename 字符串完全相同（含扩展名、区分大小写）。
    历史若有多条同名行，只取 created_at 最新的一条（相同时间用 id 大者兜底）。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_DOCUMENT_COLUMNS}
                FROM documents
                WHERE filename = %s
                ORDER BY created_at DESC, id DESC
                LIMIT 1
                """,
                (filename,),
            )
            row = cur.fetchone()
        return _document_row_to_dict(row) if row else None
    finally:
        conn.close()


def delete_document_by_key(object_key: str) -> bool:
    """
    按 object_key 删除文档记录，返回是否删除成功。
    """
    conn = _get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE object_key = %s",
                (object_key,),
            )
            deleted = cur.rowcount > 0
        conn.commit()
        return deleted
    finally:
        conn.close()
