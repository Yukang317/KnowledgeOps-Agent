"""
阶段 8.0b 结构化日志基线测试

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/logging_setup_test.py

覆盖：
  1. new_request_id：8 位十六进制、两次不同
  2. bind_request_id / bind_job_id / clear_context：上下文绑定、沿用外部 ID、清除
  3. setup_logging：两个 handler（TimedRotatingFileHandler 午夜轮转 + 控制台）、
     JSON 文件字段、contextvars 自动带进日志、清空后不带、普通 logging 日志进 JSON
  4. app.py 中间件：沿用/生成 X-Request-ID、响应头回写、异常时也清上下文
"""

from __future__ import annotations

import asyncio
import json
import logging
import string
import tempfile
from pathlib import Path
from unittest.mock import patch

import structlog

import logging_setup as ls
from logging_setup import (
    bind_job_id,
    bind_request_id,
    clear_context,
    get_logger,
    new_request_id,
    setup_logging,
)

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


def read_json_lines(path: Path) -> list[dict]:
    """把日志文件按行读出并解析成 dict 列表（每行一条 JSON）。"""
    if not path.exists():
        return []  # 文件还没创建时返回空列表，由后面的断言报失败
    return [
        json.loads(line)  # 此刻值例：{"event": "文档已索引", "level": "info", "request_id": "abc12345", ...}
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()  # 跳过空行
    ]


print("── 1. new_request_id ──")
rid_a = new_request_id()  # 此刻值例："a3f2c891"（每次随机）
rid_b = new_request_id()  # 此刻值例："7b28e40d"（与 rid_a 不同）
check("长度 8", len(rid_a), 8)
check("全是十六进制字符", all(c in string.hexdigits for c in rid_a), True)  # 每个字符都在 0-9a-fA-F 里
check("两次生成不相同", rid_a != rid_b, True)

print("\n── 2. 上下文绑定与清除 ──")
clear_context()
check("清理后上下文为空", structlog.contextvars.get_contextvars(), {})
rid = bind_request_id()
check("bind_request_id() 自动生成 8 位", len(rid), 8)
check("contextvars 里有 request_id",
      structlog.contextvars.get_contextvars().get("request_id"), rid)

clear_context()
rid_fixed = bind_request_id("gw-7d1a2b")
check("传入外部 ID 时沿用", rid_fixed, "gw-7d1a2b")
bind_job_id("job-001")
ctx = structlog.contextvars.get_contextvars()
check("job_id 绑定后两个 ID 并存",
      (ctx.get("request_id"), ctx.get("job_id")), ("gw-7d1a2b", "job-001"))
clear_context()
check("clear_context 后全部清空", structlog.contextvars.get_contextvars(), {})
check("get_logger 返回带 info 方法的 logger", hasattr(get_logger("test.mod"), "info"), True)

print("\n── 3. setup_logging（需要你抄完 setup_logging 才会通过）──")
with tempfile.TemporaryDirectory() as tmp:
    tmp_log_dir = Path(tmp) / "logs"
    tmp_log_file = tmp_log_dir / "app.log"
    with patch.object(ls, "LOG_DIR", tmp_log_dir), patch.object(ls, "LOG_FILE", tmp_log_file):
        setup_logging(level=logging.INFO)

        root = logging.getLogger()
        check("root 挂了 2 个 handler", len(root.handlers), 2)
        rot_handlers = [
            h for h in root.handlers
            if isinstance(h, logging.handlers.TimedRotatingFileHandler)
        ]
        check("有 1 个按天轮转文件 handler", len(rot_handlers), 1)
        if rot_handlers:
            h = rot_handlers[0]
            check("when=midnight", str(h.when).upper() == "MIDNIGHT", True)
            check("backupCount=30", h.backupCount, ls.LOG_RETENTION_DAYS)
            check("encoding=utf-8", getattr(h, "encoding", None), "utf-8")
        console_handlers = [h for h in root.handlers if type(h) is logging.StreamHandler]
        check("有 1 个控制台 handler", len(console_handlers), 1)

        clear_context()
        log = get_logger("test.mod")
        bind_request_id("abc12345")
        bind_job_id("job-001")
        log.info("文档已索引", object_key="docs/a.md", chunks=12)
        clear_context()
        log.info("清理后的日志", extra_key="v")

        rows = read_json_lines(tmp_log_file)
        check("日志文件已写入至少 2 行 JSON", len(rows) >= 2, True)
        if len(rows) >= 2:
            first = rows[-2]
            check("event 字段", first.get("event"), "文档已索引")
            check("level 字段", first.get("level"), "info")
            check("logger 字段", first.get("logger"), "test.mod")
            check("自定义字段 object_key", first.get("object_key"), "docs/a.md")
            check("自定义字段 chunks", first.get("chunks"), 12)
            check("request_id 自动带进日志", first.get("request_id"), "abc12345")
            check("job_id 自动带进日志", first.get("job_id"), "job-001")
            check("有 timestamp 字段",
                  isinstance(first.get("timestamp"), str) and len(first["timestamp"]) > 0, True)

            second = rows[-1]
            check("clear_context 后日志不带 request_id", "request_id" not in second, True)
            check("clear_context 后日志不带 job_id", "job_id" not in second, True)
            check("中文事件名原样输出", second.get("event"), "清理后的日志")

        # 普通标准 logging 的日志也要进 JSON（foreign_pre_chain 生效）
        logging.getLogger("old.module").warning("老式日志消息")
        rows2 = read_json_lines(tmp_log_file)
        foreign = rows2[-1] if rows2 else {}
        check("普通 logging 日志进 JSON 文件",
              "老式日志消息" in json.dumps(foreign, ensure_ascii=False), True)
        check("普通 logging 日志带 level 字段", foreign.get("level"), "warning")
        check("普通 logging 日志带 logger 字段", foreign.get("logger"), "old.module")

print("\n── 4. app.py request_id 中间件 ──")
import app as app_module  # 延迟导入：避免影响前面测试的 logging 配置


class FakeRequest:
    """假请求对象：中间件只用到 request.headers.get("X-Request-ID")。"""

    def __init__(self, headers=None):
        self.headers = headers or {}  # 此刻值例：{"X-Request-ID": "gw-7d1a2b"} 或 {}（没带请求头）


class FakeResponse:
    """假响应对象：中间件会往 response.headers 里写 X-Request-ID。"""

    def __init__(self):
        self.headers = {}  # 初始空字典，中间件写完后的值例：{"X-Request-ID": "gw-7d1a2b"}


seen = {}  # 记录请求处理期间看到的上下文，供断言检查


async def call_next_ok(request):
    # 模拟真正的路由处理函数：把当时上下文里的变量存下来（此刻值例：{"request_id": "gw-7d1a2b"}）
    seen["ctx"] = structlog.contextvars.get_contextvars().copy()
    return FakeResponse()  # 返回一个正常响应


async def call_next_boom(request):
    # 模拟路由处理抛异常：先记下上下文，再抛 RuntimeError
    seen["ctx_boom"] = structlog.contextvars.get_contextvars().copy()
    raise RuntimeError("boom")


clear_context()
req1 = FakeRequest({"X-Request-ID": "gw-7d1a2b"})
resp1 = asyncio.run(app_module.add_request_id_middleware(req1, call_next_ok))
check("沿用请求头里的 X-Request-ID", resp1.headers.get("X-Request-ID"), "gw-7d1a2b")
check("请求处理期间上下文里有 request_id",
      seen.get("ctx", {}).get("request_id"), "gw-7d1a2b")
check("请求结束后上下文被清空", structlog.contextvars.get_contextvars(), {})

req2 = FakeRequest({})
resp2 = asyncio.run(app_module.add_request_id_middleware(req2, call_next_ok))
generated = resp2.headers.get("X-Request-ID", "")
check("没带请求头时自动生成 8 位 ID", len(generated), 8)
check("响应头里的 ID 与上下文一致",
      seen.get("ctx", {}).get("request_id"), generated)

raised = False
try:
    asyncio.run(app_module.add_request_id_middleware(FakeRequest({}), call_next_boom))
except RuntimeError as exc:
    raised = (str(exc) == "boom")
check("处理函数抛异常时异常继续抛出", raised, True)
check("异常后上下文也被清空", structlog.contextvars.get_contextvars(), {})

print(f"\n结果：{passed}/{passed + failed} 通过")
raise SystemExit(0 if failed == 0 else 1)
