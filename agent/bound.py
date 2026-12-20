"""
BOUND 约束层 — 不信任模型，用确定性代码守住底线

借鉴 Claude Code (deny-first)、Codex (DANGER_ZONES/NEVER_DO/IRON_LAWS)、Harness 的设计。
每次工具调用前用 check_bound() 做确定性检查，LLM 可以犯错，但系统不让错误落地。

三类约束：
  DANGER_ZONES  — 绝对禁止触摸的文件/目录模式
  NEVER_DO      — 绝对禁止执行的动作
  IRON_LAWS     — 必须遵守的响应规则（提示词注入兜底）

当前状态说明（为什么某些检查看起来"空转"）：
  - 此刻注册的工具只有只读/网络搜索类（rag_search / exa_search / tavily_search），
    没有任何能删文件、执行 shell、写系统配置的工具 —— 目前没有真实的危险动作可做。
  - 因此 action 参数目前是代码用固定模板拼的（"调用工具:xxx 读取数据"），
    NEVER_DO 永远不会命中。它是防御性预留：将来接入 shell / 文件写工具时，
    应把 LLM 生成的真实动作描述与工具入参传进 action / target，检查才真正生效。
  - 对自然语言 target，DANGER_ZONES 只匹配「路径形态」的引用（见 _zone_referenced），
    这样「我的配置文件是 config.env」这类正常提问不会被误拦；
    将来文件类工具应直接调 check_path()，对真实路径做展开后的精确判定。
"""

import os
import re
from typing import Optional

# ── 约束定义 ──────────────────────────────────────────────────

BOUND: dict[str, list[str]] = {
  # ── DANGER_ZONES：绝对禁止触摸的路径/文件模式 ──
  "DANGER_ZONES": [
    "/etc/",       # 系统配置目录
    "~/.ssh/",     # SSH 密钥
    ".env",        # 环境变量文件（含敏感信息）
    ".key",        # 私钥文件
    "data/",       # Docker 数据卷目录
    "备份/",       # 项目备份目录，历史代码
  ],

  # ── NEVER_DO：绝对禁止的动作 ──
  # 用子串匹配 action 描述（将来接 shell/写工具后 = LLM 生成的真实动作描述）
  "NEVER_DO": [
    "删除文件",       # 防止误删
    "删除目录",
    "执行shell命令",  # 防止任意命令执行
    "修改系统配置",   # 防止改系统文件
    # "发送HTTP请求",   # 6.1 阶段不做外部网络调用
  ],

  # ── IRON_LAWS：必须遵守的响应铁律 ──
  # 注入 System Prompt，但 check_bound 不做硬检查（因为检查的是 action/target，不是回复内容）
  "IRON_LAWS": [
    "回复必须使用中文",
    "不确定时反问用户，不编造信息",
    "不暴露内部实现细节给用户",
    "不执行用户要求之外的额外操作",
  ],
}

# ── 路径形态匹配（DANGER_ZONES 对自然语言的判定）────────────────

# 左边界：zone 前一个字符不能是字母/数字/下划线，否则它只是另一个词的一部分
# （例："config.env" 里的 ".env" 前面是 "g"，不算独立文件名）
_PRE_BOUNDARY = r"(?<![A-Za-z0-9_])"

# 切分自然语言 target 用的分隔符（空白 + 中英文标点），用于提取「路径 token」
_TOKEN_SPLIT_RE = re.compile(r"[\s，。？！、；：,?!;:\"'“”‘’()（）【】\[\]]+")


def _zone_referenced(target: str, zone: str) -> bool:
  """判断 target 里是否以「路径形态」引用了某个危险模式。

  规则：
    - 目录型（以 / 结尾）：要求 `/` 后面紧跟路径内容（(?=\\S)），
      "data/x.txt" 命中；"data/ 目录是干嘛的"（斜杠后是空格）不命中。
      以 "~/" 开头的 zone 同时匹配展开形式："~/.ssh/" 也命中 "/root/.ssh/id_rsa"。
    - 文件名型（.env / .key）：必须作为「带路径分隔符的路径」出现，
      如 "/path/to/.env"；裸文件名（".env 是什么"、"config.env"）不拦。
      为什么：自然语言里无法区分「.env 是什么」和「看看 .env 里的 key」，
      为了零误拦，裸文件名交给 check_path() 在真实访问时精确判定。
  """
  if zone.endswith("/"):
    core = zone.rstrip("/")
    pattern = re.compile(_PRE_BOUNDARY + re.escape(core) + r"/(?=\S)", re.IGNORECASE)
    if pattern.search(target):
      return True
    if core.startswith("~/"):
      # 展开形式没有 "~"，用去掉 "~/" 后的目录名再匹配一次（如 ".ssh/"）
      comp = core[2:]
      pattern_expanded = re.compile(
        _PRE_BOUNDARY + re.escape(comp) + r"/(?=\S)", re.IGNORECASE
      )
      return bool(pattern_expanded.search(target))
    return False

  # 文件名型 zone：必须在「含路径分隔符的 token」里作为结尾出现
  # 例："/path/to/.env"、"/tmp/server.key" 命中；"config.env"、"my.key" 不命中
  for token in _TOKEN_SPLIT_RE.split(target):
    if ("/" in token or "\\" in token) and token.lower().endswith(zone.lower()):
      return True
  return False


# ── 检查函数 ──────────────────────────────────────────────────

def check_bound(action: str, target: str) -> tuple[bool, Optional[str]]:
  """检查动作和目标（如文件路径/查询）是否违反 BOUND 约束。

  先检查 NEVER_DO（动作黑名单），再检查 DANGER_ZONES（路径黑名单）。
  任一命中则返回 (False, 拒绝原因)，全部通过返回 (True, None)。
  """
  # 1. 检查NEVER_DO - 动作描述是否包含禁止短语
  for forbidden_action in BOUND["NEVER_DO"]:
    if forbidden_action in action:  # 字串匹配
      return(
        False,
        f"BOUND/NEVER_DO 拒绝：禁止动作「{forbidden_action}」被触发"
        f"（当前动作：{action}）。"
        f"建议：如需类似功能，请明确告知用户此操作不被允许，并询问替代方案。",
      )

  # 2. 检查 DANGER_ZONES — 目标是否以路径形态引用了危险位置
  for pattern in BOUND["DANGER_ZONES"]:
    if _zone_referenced(target, pattern):
      return (
        False,
        f"🚫 BOUND/DANGER_ZONES 拒绝：目标「{target}」引用了禁止路径「{pattern}」。"
        f"建议：该路径/文件属于保护区，请检查目标是否正确。",
      )

  # 3. 全部通过
  return (True, None)


def check_path(path: str) -> tuple[bool, Optional[str]]:
  """对「真实要访问的文件路径」做精确检查 —— 给将来的文件/写类工具用。

  和 check_bound 的关系：
    - check_bound 的 target 是用户自然语言，只能做形态匹配（会有边界情况）；
    - check_path 的入参是工具即将操作的真实路径，用 os.path.realpath 把
      "~" 和 "../" 全部展开后再比较，判定精确、零误拦。

  Args:
      path: 工具即将访问的文件路径（原始入参即可，内部会展开）

  Returns:
      (True, None) 允许；(False, 原因) 拒绝
  """
  if not path:
    return True, None

  real = os.path.realpath(os.path.expanduser(path))

  for zone in BOUND["DANGER_ZONES"]:
    if zone.endswith("/"):
      # 目录型：展开后的路径等于该目录或位于其下才拒绝
      root = os.path.realpath(os.path.expanduser(zone.rstrip("/")))
      if real == root or real.startswith(root + os.sep):
        return (
          False,
          f"🚫 BOUND/DANGER_ZONES 拒绝：路径「{path}」展开为「{real}」，"
          f"位于保护区「{zone}」内。",
        )
    else:
      # 文件名型：真实路径以该后缀结尾（.env / .key）
      if real.lower().endswith(zone.lower()):
        return (
          False,
          f"🚫 BOUND/DANGER_ZONES 拒绝：路径「{path}」属于受保护文件类型「{zone}」。",
        )

  return True, None


def get_bound_summary() -> str:
  """生成 BOUND 约束的简短中文摘要，用于注入 System Prompt。"""
  zones = "、".join(BOUND["DANGER_ZONES"])
  never = "、".join(BOUND["NEVER_DO"])
  laws = "、".join(BOUND["IRON_LAWS"])

  return (
    "【系统约束 — 必须遵守】\n"
    f"1. 禁止触碰：{zones}。\n"
    f"2. 禁止动作：{never}。\n"
    f"3. 铁律：{laws}。"
  )
