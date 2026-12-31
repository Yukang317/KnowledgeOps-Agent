"""
BOUND 约束层 — 不信任模型，用确定性代码守住底线

借鉴 Claude Code (deny-first)、Codex (DANGER_ZONES/NEVER_DO/IRON_LAWS)、Harness 的设计。
每次工具调用前统一走 check_tool_call() / check_bound() 做确定性检查，
LLM 可以犯错，但系统不让错误落地。

三层检查分别对应「真实动作 / 真实入参 / 响应铁律」：
  1. 真实动作（能力白名单，deny-first）：工具注册表声明的能力必须落在
     ALLOWED_CAPABILITIES 内（当前只放行 READ_ONLY / NETWORK；WRITE 与未知能力默认拒绝）。
     检查对象是注册表里的真实分类，不是调用时临时拼的固定文案。
  2. 真实入参（DANGER_ZONES / NEVER_DO）：
     - DANGER_ZONES 检查的是工具真正拿到的输入（用户问题 / plan step input / query），
       自然语言先做「路径形态」匹配（_zone_referenced），再把路径 token 用
       os.path.realpath 规范化后比较（消除 ~、.. 等写法绕过）；
       将来文件类工具直接调 check_path()，对真实路径做展开后的精确判定。
     - NEVER_DO 检查自由动作描述（将来 shell / 写工具传入的 LLM 生成动作文本）；
       当前只读/网络工具的 action 由能力映射生成，真实动作门由能力白名单负责。
  3. IRON_LAWS：注入 System Prompt 的响应铁律（check_bound 不做硬检查）。
"""

import os
import re
from typing import Optional

# ── 能力分类与动作描述（注册表、安检、三个调用点共用同一份定义）──────

BOUND_READ_ONLY = "READ_ONLY"   # 只读内部数据（Milvus / PG），不碰外网
BOUND_NETWORK = "NETWORK"       # 需要发 HTTP 请求的外部搜索
BOUND_WRITE = "WRITE"           # 会写文件 / 数据库（预留；默认拒绝）

# 能力分类 → 人类可读动作描述（写进 trace / 拒绝信息）
BOUND_ACTION_MAP: dict[str, str] = {
  BOUND_READ_ONLY: "读取数据",
  BOUND_NETWORK: "网络搜索",
  BOUND_WRITE: "写入数据",
}

# deny-first：只放行明确声明为安全的能力；不在集合里的一律拒绝
ALLOWED_CAPABILITIES: frozenset[str] = frozenset({BOUND_READ_ONLY, BOUND_NETWORK})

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

  # ── NEVER_DO：绝对禁止的动作描述（自由动作文本的兜底）──
  # 当前只读/网络工具的真实动作门在 ALLOWED_CAPABILITIES；
  # 这里留给将来 shell/写工具：用子串匹配 LLM 生成的真实动作描述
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


def _extract_path_tokens(target: str) -> list[str]:
  """从自然语言 / 工具入参里提取「可能是路径」的 token，供 realpath 检查用。

  规则：
    - 跳过 URL（含 "://"），避免把 https://example.com/etc/foo 误判成本地路径；
    - 跳过只提到目录本身、以 / 或 \\ 结尾的 token（"data/"、"~/.ssh/"），
      这类自然语言提问（"data/ 目录是干嘛的"）按零误拦原则放行；
    - 必须含路径分隔符（/ 或 \\）才算路径：裸文件名（".env"、"my.key"）
      在自然语言里无法区分提问还是访问，交给真实文件工具的 check_path()。
  """
  tokens: list[str] = []
  for raw in _TOKEN_SPLIT_RE.split(target):
    token = raw.strip()
    if not token or "://" in token:
      continue
    if token.endswith(("/", "\\")):
      continue
    if "/" not in token and "\\" not in token:
      continue
    tokens.append(token)
  return tokens


def _realpath_in_zone(path: str, zone: str, *, dir_itself_counts: bool) -> bool:
  """把 path 用 realpath 展开后，判断是否落在某个 DANGER_ZONES 模式内。

  Args:
    path: 待检查的路径 token 或真实路径
    zone: BOUND["DANGER_ZONES"] 中的一项
    dir_itself_counts: 目录型 zone 是否把「目录本身」也算命中。
      真实文件访问（check_path）算命中；自然语言里「~/.ssh 目录是什么」不算。

  Returns:
    True 表示命中保护区
  """
  real = os.path.realpath(os.path.expanduser(path))
  if zone.endswith("/"):
    root = os.path.realpath(os.path.expanduser(zone.rstrip("/")))
    if dir_itself_counts:
      return real == root or real.startswith(root + os.sep)
    return real.startswith(root + os.sep)
  # 文件名型 zone（.env / .key）：真实路径以该后缀结尾
  return real.lower().endswith(zone.lower())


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

  先检查 NEVER_DO（动作描述黑名单），再检查 DANGER_ZONES（路径黑名单）。
  DANGER_ZONES 同时做两件事：
    1. _zone_referenced：自然语言句子里以「路径形态」引用危险位置的快速匹配；
    2. _extract_path_tokens + realpath：把路径 token 规范化后比较，
       拦截 /tmp/../etc/passwd、~/.ssh/id_rsa、data/x.txt 这类写法。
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

  # 2. 检查 DANGER_ZONES — 自然语言路径形态 + 真实路径规范化
  path_tokens = _extract_path_tokens(target)
  for pattern in BOUND["DANGER_ZONES"]:
    hit = _zone_referenced(target, pattern) or any(
      _realpath_in_zone(token, pattern, dir_itself_counts=False)
      for token in path_tokens
    )
    if hit:
      return (
        False,
        f"🚫 BOUND/DANGER_ZONES 拒绝：目标「{target}」引用了禁止路径「{pattern}」。"
        f"建议：该路径/文件属于保护区，请检查目标是否正确。",
      )

  # 3. 全部通过
  return (True, None)


def check_tool_call(
  tool_name: str,
  bound_category: str,
  tool_input: str,
) -> tuple[bool, Optional[str]]:
    """工具调用前的统一安检入口（tool_execute / task_step_executor / inspire_diverge 共用）。
    DANGER_ZONES 做自然语言匹配 + realpath规范化。

    和 check_bound 的分工：
      - bound_category 来自工具注册表对「真实动作类型」的声明，先过 deny-first 能力白名单；
      - tool_input 是工具真正要用的入参（用户问题 / plan step input / 发散 query），
        再交给 check_bound 做 NEVER_DO + DANGER_ZONES。

    Args:
      tool_name: 注册表里的工具名，用于拒绝文案和 trace
      bound_category: 注册表声明的能力分类（READ_ONLY / NETWORK / WRITE / 未知）
      tool_input: 本次工具调用的真实入参

    Returns:
      (True, None) 允许；(False, 原因) 拒绝
    """
    # ① 真实动作：能力白名单（deny-first）。WRITE 与未知能力在这里就被拒绝，
    #    不依赖调用方拼接的 action 文案是否能匹配 NEVER_DO 短语
    if bound_category not in ALLOWED_CAPABILITIES:
      return (
        False,
        f"🚫 BOUND/CAPABILITY 拒绝：工具「{tool_name}」声明能力"
        f"「{bound_category or 'UNKNOWN'}」未授权"
        f"（当前只允许：{'、'.join(sorted(ALLOWED_CAPABILITIES))}）。",
      )

    # ② 真实入参：用注册表能力还原动作描述，再检查入参里的危险路径
    action_desc = BOUND_ACTION_MAP.get(bound_category, "未知操作")
    action = f"调用工具:{tool_name} {action_desc}"
    return check_bound(action, tool_input)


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

  #  /tmp/../etc/passwd、/root/./.ssh/id_rsa、data/../data/x.txt这类绕过写法会被拦截
  #  同时保持config.env、data/ 目录、URL 里的 /etc/ 等正常提问不会误拦
  real = os.path.realpath(os.path.expanduser(path))

  for zone in BOUND["DANGER_ZONES"]:
    if _realpath_in_zone(path, zone, dir_itself_counts=True):
      if zone.endswith("/"):
        # 目录型：展开后的路径等于该目录或位于其下才拒绝
        return (
          False,
          f"🚫 BOUND/DANGER_ZONES 拒绝：路径「{path}」展开为「{real}」，"
          f"位于保护区「{zone}」内。",
        )
      # 文件名型：真实路径以该后缀结尾（.env / .key）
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
