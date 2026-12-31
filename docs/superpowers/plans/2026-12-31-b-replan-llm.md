# 路线 B 第一切片 · LLM 动态重规划 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `agent/task_replan.py` 从纯规则路由升级为「规则短路 + LLM 动态重规划剩余步骤」，保留 `max_steps` / 失败停止兜底，并配 mock 单测与真实 DeepSeek 小评测。

**Architecture:** 主图结构不变；`task_replan` 节点先跑规则 `_evaluate_rules`，未命中时调 1 次 LLM 输出 `action + remaining_steps`，程序校验/重编号后写回 `plan` 或 `plan_stop_reason="replan_stop"`；`get_replan_route_key` 改为只读 state 的纯函数（先看 `plan_stop_reason=="replan_stop"`，否则重跑规则），保证一次 replan 只调 1 次 LLM。已执行前缀冻结不动。

**Tech Stack:** Python 3.12、LangGraph、langchain_core messages、`agent.llm_setting.invoke_llm`（DeepSeek）、独立脚本式测试（非 pytest）。

**Spec:** `docs/路线B第一切片_LLM动态重规划_规格.md`

## Global Constraints

- 已执行前缀冻结：`新 plan = plan[:current_step] + remaining`，只重写未开始部分，重编号 `step_id` 1..N。
- 一次 replan 最多 1 次 LLM 调用；`get_replan_route_key` 不调 LLM。
- 规则短路优先级不变且先于 LLM：`completed` → `max_steps` → `step_failed` → 才 `continue`。
- 常量：`REPLAN_RESULT_MAX_CHARS = 500`（截断补「…（已截断）」）、`REPLAN_MAX_NEW_STEPS = 5`；条数上限取 `min(REPLAN_MAX_NEW_STEPS, max_plan_steps - current_step)`，超限整份回退，不静默截断。
- 解析/调用任何异常、非法结构、非法工具名（必须 `None` 或在 `list_tools()` 名单内）、`action=continue` 但剩余为空 → 回退，旧 plan 原样继续。
- 不新增 State 字段、不改 BOUND、不改 `task_step_executor` / `task_aggregate` / 主图边。
- 新写代码按 CLAUDE.md 旁注式注释 + 函数 docstring（中文注释、英文代码）。

## Review Focus

- 同一 session 的 PG 检查点残留上一轮 `plan_stop_reason`（如 `completed`）→ `task_planner` 必须每轮重置为 `""`，否则路由键误判。
- LLM 返回的 `remaining_steps` 条数刚好等于剩余预算 `max_steps - current_step` → 合法；多 1 条 → 回退。
- 回退时 `task_replan` 返回 `{}` 后，`get_replan_route_key` 必须仍返回 `"continue"`（旧 plan 继续），不能变成死循环或直接 aggregate。
- LLM 返回 `action=stop` 与 `plan_stop_reason="replan_stop"` 后在下一轮不会残留干扰（`task_planner` 重置已覆盖）。
- 工具名大小写/空白：`_normalize_step` 已 strip；`tool` 字段为字符串但不在注册表（LLM 编造）→ 回退。
- 输入 `plan` 被误改：`plan = list(state.get(PLAN, []))` 拷贝后拼接，避免修改 state 原列表。

---

### Task 1: 规则拆分 + 路由键纯函数 + `task_planner` 重置停止原因

**Files:**
- Modify: `agent/task_replan.py`（全文重构为规则层骨架）
- Modify: `agent/task_planner.py`（`task_planner` 返回值加 `PLAN_STOP_REASON: ""`）
- Test: `test/agent_replan_test.py`（新建，规则层用例）
- Commit: 规格/流程图文档 + Task 1 改动

**Interfaces:**
- Produces:
  - `_evaluate_rules(state: MainState) -> tuple[str, str]`（`"continue"|"aggregate"`, 停止原因或 `""`）
  - `get_replan_route_key(state: MainState) -> str`
  - `task_replan(state: MainState, config: RunnableConfig | None = None) -> dict`（Task 1 阶段仍仅规则，不调 LLM）
  - `task_planner` 返回 dict 新增 `StateField.PLAN_STOP_REASON: ""`

- [ ] **Step 1: 建分支并先提交规格与图**

```bash
cd /root/assistant/personal_assistant
git checkout -b feature/b-replan-llm
git add docs/路线B第一切片_LLM动态重规划_规格.md docs/路线B第一切片_流程图.md docs/路线B第一切片_流程图.html docs/superpowers/plans/2026-12-31-b-replan-llm.md
git commit -m "docs: 路线B第一切片 LLM 动态重规划规格与流程图"
```

- [ ] **Step 2: 写失败测试（规则层）**

新建 `test/agent_replan_test.py`，风格同 `test/agent_plan_test.py`（独立脚本，`PYTHONPATH=. uv run python test/agent_replan_test.py`，打印通过/失败数，失败时退出码 1）。先写 4 个用例（用 `unittest.mock.patch` 的 mock 工具函数）：

- `rule_completed`: plan 2 步、current_step=2 → `task_replan(state)` 返回 `{PLAN_STOP_REASON: "completed"}`，`get_replan_route_key` == `"aggregate"`，且 `agent.task_replan.get_llm` 未被调用（用 `patch(... ) as m_llm`，断言 `m_llm.call_count == 0`）。
- `rule_max_steps`: plan 5 步、current_step=3、max_plan_steps=3 → `"max_steps"`、aggregate、未调 LLM。
- `rule_step_failed`: 2 步 plan、current_step=1、最后一条 step_results `success=False` → `"step_failed"`、aggregate、未调 LLM。
- `planner_resets_stop_reason`: patch `agent.task_planner.get_llm` 返回 mock LLM（content 为合法 1 步 JSON），调用 `task_planner(state)`（state 带 `PLAN_STOP_REASON: "completed"`），断言返回 dict 含 `StateField.PLAN_STOP_REASON` 且值为 `""`。

运行：`PYTHONPATH=. uv run python test/agent_replan_test.py`，期望失败（导入/函数缺失）。

- [ ] **Step 3: 实现规则层**

`agent/task_replan.py` 改为：

```python
DEFAULT_MAX_PLAN_STEPS = 5
REPLAN_RESULT_MAX_CHARS = 500
REPLAN_MAX_NEW_STEPS = 5

def _evaluate_rules(state: MainState) -> tuple[str, str]: ...  # 原 _evaluate_replan 逻辑，3 条规则不变
def get_replan_route_key(state: MainState) -> str:
    # 若 state.plan_stop_reason == "replan_stop" → "aggregate"；否则 _evaluate_rules(state)[0]
def task_replan(state: MainState, config: RunnableConfig | None = None) -> dict:
    # 调用 _evaluate_rules；aggregate 时返回 {PLAN_STOP_REASON: stop_reason}；continue 时返回 {}（Task 2 再接 LLM）
```

`agent/task_planner.py` 的 `task_planner` 返回值改为：

```python
return {
    StateField.PLAN: plan,
    StateField.CURRENT_STEP: 0,
    StateField.STEP_RESULTS: [],
    StateField.PLAN_STOP_REASON: "",
}
```

注意：`task_replan` 的 docstring/旁注同步更新（规则短路、不调 LLM 的说明在 Task 2 补全）。

- [ ] **Step 4: 跑测试**

Run: `PYTHONPATH=. uv run python test/agent_replan_test.py`
Expected: 4/4 通过。
Run: `PYTHONPATH=. uv run python test/agent_plan_test.py`
Expected: 7/7 通过（`replan_max_steps` 仍命中规则 2，未调 LLM）。

- [ ] **Step 5: Commit**

```bash
git add agent/task_replan.py agent/task_planner.py test/agent_replan_test.py
git commit -m "refactor(replan): 拆分 _evaluate_rules 并让 task_planner 重置 plan_stop_reason"
```

---

### Task 2: LLM 重规划（prompt / 解析 / 节点 / trace）

**Files:**
- Modify: `agent/task_replan.py`（加 prompt、解析、LLM 调用、节点逻辑）
- Modify: `agent/trace.py`（新增 `trace_plan_replanned`）
- Test: `test/agent_replan_test.py`（补齐 mock 用例）

**Interfaces:**
- Produces:
  - `build_replan_messages(state: MainState) -> list[BaseMessage]`（SystemMessage + HumanMessage；含用户任务、`list_tools()` 工具表、带执行标记的当前 plan、截断后的 step_results、`current_step`、`max_plan_steps`、剩余预算）
  - `_truncate_result(text: str, limit: int = REPLAN_RESULT_MAX_CHARS) -> str`（超长截断并追加 `"…（已截断）"`）
  - `_parse_replan_json(raw: str, current_step: int, max_steps: int) -> tuple[str, list[dict] | None, str]`（返回 `("stop", None, "")` / `("continue", cleaned_steps, "")` / `("fallback", None, 错误原因)`）
  - `_llm_replan(state: MainState, model: BaseChatModel) -> tuple[str, list[dict] | None, str]`（调 `invoke_llm(messages, model=model, session_id=..., node_name="task_replan")`；异常/解析失败返回 `("fallback", None, 原因)`）
  - `task_replan(state, config=None) -> dict`：规则 aggregate → 写原因；否则调 `get_llm()` + `_llm_replan` →
    - `stop` → `{PLAN_STOP_REASON: "replan_stop"}`
    - `continue` → `new_plan = plan[:current_step] + remaining`（浅拷贝 list，重编号 `step_id` 1..N）→ `{PLAN: new_plan}`
    - `fallback` → `{}`
    - 有 `trace_id` 时写 `trace_plan_replanned(...)`
  - `agent/trace.py`：`trace_plan_replanned(trace_id: str, session_id: str, *, action: str, steps_before: int, steps_after: int, changed: bool, latency_ms: int, error: str = "") -> None`，事件名 `"plan_replanned"`。

- [ ] **Step 1: 写失败测试（LLM 路径，mock `invoke_llm`）**

在 `test/agent_replan_test.py` 增加用例（patch 目标：`agent.task_replan.get_llm` 和 `agent.task_replan.invoke_llm`，或直接让 `invoke_llm` mock 返回 `MagicMock(content=...)`；调用次数用 `m.call_count` 断言）：

- `llm_rewrite_remaining`: plan 3 步 current_step=1，LLM 返回 `{"action":"continue","remaining_steps":[{"description":"换关键词重搜","tool":"rag_search","input":"LangGraph checkpoint"},{"description":"汇总","tool":null,"input":"整理"}],"reason":"结果不相关"}` → 返回 `{PLAN: [...]}`：长度 3，`plan[0]` 为原步骤 1 对象不变，`plan[1].description == "换关键词重搜"`，`step_id` 依次 1,2,3，`tool` 分别是 rag_search/None；`invoke_llm` 恰好调用 1 次。
- `llm_rewrite_extra_budget_ok`: current_step=1、max_steps=5、原 plan 4 步 → LLM 返回 4 条（预算=4）合法，新 plan 长度 5。
- `llm_too_many_steps_fallback`: current_step=1、max_steps=5 → LLM 返回 5 条 → 回退 `{}`（上限 = 4），plan 不变。
- `llm_stop`: LLM 返回 `{"action":"stop","remaining_steps":[],"reason":"信息已够"}` → 返回 `{PLAN_STOP_REASON: "replan_stop"}`；把结果并入 state 后 `get_replan_route_key` == `"aggregate"`。
- `llm_keep_same`: LLM 原样返回旧剩余 2 步 → 返回 `{PLAN: ...}` 内容等价（description/tool/input 不变，step_id 1..3）。
- `llm_bad_json_fallback`: content = `"not json"` → `{}`，plan 不变。
- `llm_bad_action_fallback`: `{"action":"other","remaining_steps":[...]}` → `{}`。
- `llm_continue_empty_fallback`: `{"action":"continue","remaining_steps":[]}` → `{}`。
- `llm_unknown_tool_fallback`: remaining 里 `tool:"google_search"` → `{}`。
- `llm_invalid_step_fallback`: remaining 里一项 `{"description":"","input":"","tool":null}` → `{}`。
- `llm_exception_fallback`: `invoke_llm` 抛 `RuntimeError("timeout")` → `{}`，plan 不变。
- `route_key_pure_no_llm`: 构造 `PLAN_STOP_REASON="replan_stop"` 的 state，调 `get_replan_route_key` → `"aggregate"`，且 `agent.task_replan.get_llm` / `invoke_llm` 调用次数为 0。
- `fallback_route_still_continue`: 上一用例回退后的 state（plan 不变、无 stop_reason）→ `get_replan_route_key` == `"continue"`。
- `trace_event_written`: state `TRACE_ID="t-1"`，patch `agent.task_replan.trace_plan_replanned` 断言被调 1 次且 `action` 正确。

- [ ] **Step 2: 运行确认失败**

Run: `PYTHONPATH=. uv run python test/agent_replan_test.py` → 新用例失败。

- [ ] **Step 3: 实现**

实现 `_truncate_result`、`build_replan_messages`（SystemMessage 写清角色/规则/JSON 输出格式，HumanMessage 放任务 + 上下文；工具表格式与 `task_planner.generate_plan_steps` 一致 `- name: description`）、`_parse_replan_json`（剥 ``` 代码块 → `json.loads` → dict → action 小写 → stop 直接返回 → 校验 continue / list 非空 / 条数 ≤ `min(REPLAN_MAX_NEW_STEPS, max_steps - current_step)` / 每项 `_normalize_step` 非 None / tool 为 None 或在 `{t["name"] for t in list_tools()}` → 返回清洗后列表）、`_llm_replan`、`task_replan` 节点整合、`trace_plan_replanned`（仿 `trace_plan_aggregate` 写 `log_event`）。

`_parse_replan_json` 内 step_id 由调用方 `task_replan` 统一重编号；解析阶段 `_normalize_step(item, fallback_index=i)` 即可。

- [ ] **Step 4: 跑测试 + 回归 + 编译**

Run: `PYTHONPATH=. uv run python test/agent_replan_test.py` → 全部通过。
Run: `PYTHONPATH=. uv run python test/agent_plan_test.py` → 7/7；如 `task_replan` continue 路径被直接调用而触发真实 `get_llm`，在该测试补 `patch("agent.task_replan.get_llm")`（或 `invoke_llm`）返回 mock，断言原有 7 条仍通过。
Run: `python -m py_compile agent/task_replan.py agent/task_planner.py agent/trace.py` → 无输出。

- [ ] **Step 5: Commit**

```bash
git add agent/task_replan.py agent/trace.py test/agent_replan_test.py
git commit -m "feat(replan): task_replan 支持 LLM 动态重写剩余步骤并保留规则兜底"
```

---

### Task 3: 真实 DeepSeek 小评测脚本 `scripts/eval_replan.py`

**Files:**
- Create: `eval_results/replan_eval/cases.json`
- Create: `scripts/eval_replan.py`
- Test: 脚本自带 `--dry-run`（或 mock 模式）冒烟，不额外加单测文件

**Interfaces:**
- Consumes: `agent.task_replan._evaluate_rules`、`task_replan`、`_parse_replan_json`；`agent.state.StateField`
- Produces: `eval_results/replan_eval/run_<YYYYMMDD_HHMMSS>.json`：
  ```json
  {
    "timestamp": "20261231_...",
    "cases": [
      {"id": "...", "expected": "rewrite|keep|stop|skip", "note": "...",
       "rule": {"route": "continue|aggregate", "stop_reason": ""},
       "llm": {"action": "continue|stop|fallback", "plan_after": [...],
               "stop_reason": "", "llm_calls": 1, "cost_yuan": 0.0012, "error": ""},
       "judgement": "pass|fail|manual"}
    ],
    "summary": {"total": 8, "llm_calls": 8, "cost_yuan": 0.01, "judgement": {"pass": 7, "fail": 1}}
  }
  ```

- [ ] **Step 1: 写样本 `eval_results/replan_eval/cases.json`（6–8 条，JSON 数组）**

每条字段：`id / user_question / plan / step_results / current_step / max_plan_steps / expected / note`。覆盖 spec §5.3 六类场景：
1. `empty_rag_result`: 第 1 步 rag_search 结果为空或「未找到相关内容」→ `expected: "rewrite"`（换关键词重写剩余）。
2. `sufficient_info_keep`: 第 1 步结果已含足够信息，剩余步骤原本合理 → `expected: "keep"`。
3. `enough_stop`: 已完成步骤结果足以回答任务，剩余步骤只是重复检索 → `expected: "stop"`。
4. `redundant_skip`: 原 plan 剩余里有重复检索步骤 → `expected: "skip"`（剩余步骤数减少）。
5. `missing_summary_add`: 原 plan 剩余缺少 `tool=null` 汇总步骤 → `expected: "rewrite"`（补齐汇总步）。
6. `normal_proceed`: 正常检索结果，剩余步骤合理 → `expected: "keep"`。
（可加 2 条同类变体凑 8 条；`case_id` 与 `note` 用中文。）

- [ ] **Step 2: 写脚本 `scripts/eval_replan.py`**

要点：
- 读 `cases.json`（路径 `ROOT / "eval_results" / "replan_eval" / "cases.json"`）；
- 每条 case 构造 `MainState`（`SESSION_ID="eval-replan-<id>"`、`USER_QUESTION`、`PLAN`、`CURRENT_STEP`、`STEP_RESULTS`、`MAX_PLAN_STEPS`、`TRACE_ID=""`）；
- 规则版：调 `_evaluate_rules(state)`；LLM 版：调 `task_replan(state)`（真实 DeepSeek，走 `invoke_llm` 记账，需 `.env` 与 PG 可用），统计调用次数（简单计数：调用前后对比，或记录 `task_replan` 内无异常即可固定为 1，失败路径为已尝试 1 次）、费用从 `invoke_llm` 返回的 `response.usage_metadata` 按 DeepSeek 单价估算（或读 `llm_usage` 当日增量，脚本里写清口径）；
- 人工判定：脚本按 `expected` 与 LLM 结果做机械初判（如 `stop` 期望 action=stop；`keep` 期望新 plan 剩余与旧剩余 description/tool/input 相同；`rewrite/skip` 期望 changed），标 `judgement: "pass"|"fail"`，并在终端打印每条结果供人工复核；
- 落盘 `run_<ts>.json` + 终端摘要（总条数、调用次数、总成本、pass/fail 数）；
- 支持 `--id <case_id>` 只跑一条，便于调试。

- [ ] **Step 3: 冒烟编译**

Run: `python -m py_compile scripts/eval_replan.py` → 无输出。

- [ ] **Step 4: 真实运行**

Run: `PYTHONPATH=. uv run python scripts/eval_replan.py`
Expected: 生成 `eval_results/replan_eval/run_*.json`；打印 6–8 条结果与成本；无异常。若本机无 `.env` key / PG 不可用，停下来向用户说明并请用户提供环境后再跑。

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_replan.py eval_results/replan_eval/
git commit -m "feat(eval): 新增 replan 真实 LLM 小评测脚本与样本"
```

---

### Task 4: 回归、收尾与文档

**Files:**
- Modify: `docs/上次会话成果.md`、`docs/待办清单_20261225.md`（如需）
- Create: dev log（按 dev-logger 技能/既有格式）

- [ ] **Step 1: 跑相关回归**

```bash
PYTHONPATH=. uv run python test/agent_replan_test.py
PYTHONPATH=. uv run python test/agent_plan_test.py
PYTHONPATH=. uv run python test/bound_test.py
python -m py_compile agent/task_replan.py agent/task_planner.py agent/trace.py scripts/eval_replan.py
```
Expected: 全绿（bound 47/47；若环境缺依赖，记录实际输出，不声称通过）。

- [ ] **Step 2: 用户审 diff 后收尾**

向用户展示关键 diff（`task_replan.py` 核心段落、trace 新事件、评测 run 摘要），按 dev-logger 记录开发日志 + 更新状态文件，提交。

---

## 自检（规格对照）

- §3.1 常量 → Task 1/2 ✔
- §3.2 规则短路、LLM 调用、prompt、解析校验、应用、trace → Task 1/2 ✔
- §3.3 路由键纯函数 → Task 1/2 ✔
- §4 边界（失败即停、前缀冻结、不改 aggregate/BOUND） → Global Constraints + Task 2 ✔
- §5.1 mock 单测场景 → Task 2 Step 1 用例清单 ✔；§5.2 回归 → Task 2 Step 4 + Task 4 ✔
- §5.3 真实评测脚本与 6–8 条样本 → Task 3 ✔
