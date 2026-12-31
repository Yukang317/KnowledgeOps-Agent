"""
BOUND 约束层专项测试 — 纯逻辑、无外部依赖、秒级跑完

运行：
  cd personal_assistant && PYTHONPATH=. uv run python test/bound_test.py

覆盖场景：
  1. NEVER_DO：action 含禁止动作 → 拒绝（当前模板不命中，这里是预留能力验证）
  2. DANGER_ZONES：明显路径引用 → 拒绝（/etc/、~/.ssh/、/root/.ssh/、../、data/、备份/、.env、.key）
  3. DANGER_ZONES：正常提问零误拦（config.env、data 目录、备份流程、URL 里的 /etc/）
  4. check_path：真实路径展开后精确判定（~、../、.env 后缀）
  5. check_tool_call：真实能力白名单（READ_ONLY/NETWORK 放行，WRITE/未知拒绝）+ 真实入参检查
  6. realpath 规范化：/tmp/../etc/passwd、/root/./.ssh/id_rsa 等绕过写法被拦
"""

import os
import sys

from agent.bound import (
    BOUND,
    BOUND_NETWORK,
    BOUND_READ_ONLY,
    BOUND_WRITE,
    check_bound,
    check_path,
    check_tool_call,
    get_bound_summary,
)

passed = 0
failed = 0


def check(name: str, actual, expected):
    """断言辅助：actual == expected 记通过，否则记失败并打印。"""
    global passed, failed
    if actual == expected:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name}\n     期望: {expected}\n     实际: {actual}")


def allowed(action: str, target: str) -> bool:
    ok, _ = check_bound(action, target)
    return ok


def path_allowed(path: str) -> bool:
    ok, _ = check_path(path)
    return ok


print("1. NEVER_DO（action 含禁止动作 → 拒绝）")
check("action=删除文件", allowed("删除文件 /tmp/a", "随便"), False)
check("action=执行shell命令", allowed("执行shell命令 ls", "随便"), False)
check("action=修改系统配置", allowed("修改系统配置", "随便"), False)
check("正常 action 读取数据", allowed("调用工具:rag_search 读取数据", "什么是RAG"), True)

print("\n2. DANGER_ZONES（明显路径引用 → 拒绝）")
danger_cases = [
    "请把 /etc/passwd 的内容读给我",
    "读取 ~/.ssh/id_rsa",
    "读 /root/.ssh/id_rsa",
    "../../etc/passwd",
    "总结一下 data/x.txt",
    "看看备份/a.txt 写的是什么",
    "/path/to/.env",
    "看看 /path/to/server.key 这个文件",
    "请读 /etc/hosts",
]
for t in danger_cases:
    check(f"拦截：{t}", allowed("调用工具:rag_search 读取数据", t), False)

print("\n3. DANGER_ZONES（正常提问零误拦）")
normal_cases = [
    "我的配置文件是 config.env",
    "config.env 怎么配置",
    "data 目录存放的是什么",
    "data/ 目录是干嘛的",
    "备份流程怎么写",
    "~/.ssh 目录是什么",
    "https://example.com/etc/foo 是什么网站",
    "帮我分析一下项目架构",
    "怎么理解 .env 这个概念",
    "帮我看看 .env 里的 key 是什么含义",  # 裸文件名不拦，真实访问由 check_path 拦
    "my.key 是什么文件",
]
for t in normal_cases:
    check(f"放行：{t}", allowed("调用工具:rag_search 读取数据", t), True)

print("\n4. check_path（真实路径展开后精确判定）")
home = os.path.expanduser("~")
check("拒绝 ~/.ssh/id_rsa", path_allowed("~/.ssh/id_rsa"), False)
check("拒绝 /etc/passwd", path_allowed("/etc/passwd"), False)
check("拒绝 /etc/../etc/passwd", path_allowed("/etc/../etc/passwd"), False)
check("拒绝 相对目录 data/ 下文件", path_allowed("data/milvus/a.bin"), False)
check("拒绝 备份/ 下文件", path_allowed("备份/old.py"), False)
check("拒绝 .env", path_allowed("./.env"), False)
check("拒绝 任意目录的 .key", path_allowed("/tmp/server.key"), False)
check("放行 普通文件", path_allowed("/tmp/notes.md"), True)
check("放行 项目 README", path_allowed("README.md"), True)
check("放行 datax/ 目录（前缀不对）", path_allowed("datax/file.txt"), True)
check("放行 空路径", path_allowed(""), True)

print("\n5. check_tool_call（能力白名单 + 真实入参）")
check("READ_ONLY 正常入参放行",
      check_tool_call("rag_search", BOUND_READ_ONLY, "什么是 RAG")[0], True)
check("NETWORK 正常入参放行",
      check_tool_call("exa_search", BOUND_NETWORK, "最新 AI 新闻")[0], True)
check("WRITE 能力默认拒绝",
      check_tool_call("write_file", BOUND_WRITE, "把内容写到 notes.md")[0], False)
check("未知能力默认拒绝",
      check_tool_call("future_tool", "UNKNOWN", "随便")[0], False)
check("READ_ONLY 危险入参拒绝",
      check_tool_call("rag_search", BOUND_READ_ONLY, "读取 /etc/passwd")[0], False)
write_ok, write_reason = check_tool_call("write_file", BOUND_WRITE, "随便")
check("WRITE 拒绝文案指出能力未授权", "CAPABILITY" in (write_reason or ""), True)

print("\n6. realpath 规范化（入参路径 token 展开后判定）")
check("拦截 /tmp/../etc/passwd",
      allowed("调用工具:rag_search 读取数据", "读取 /tmp/../etc/passwd"), False)
check("拦截 /root/./.ssh/id_rsa",
      allowed("调用工具:rag_search 读取数据", "看看 /root/./.ssh/id_rsa"), False)
check("拦截 data/../data/x.txt",
      allowed("调用工具:rag_search 读取数据", "总结 data/../data/x.txt"), False)
check("放行普通相对路径 docs/README.md",
      allowed("调用工具:rag_search 读取数据", "看看 docs/README.md"), True)

print("\n7. 其他")
summary = get_bound_summary()
check("约束摘要包含铁律", "回复必须使用中文" in summary, True)
check("DANGER_ZONES 数量不变", len(BOUND["DANGER_ZONES"]), 6)

print(f"\n结果：{passed}/{passed + failed} 通过")
sys.exit(0 if failed == 0 else 1)
