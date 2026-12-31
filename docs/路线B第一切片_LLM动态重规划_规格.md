# 路线 B 第一切片 · LLM 动态重规划 · 一页纸规格（2026-12-31）

> 依据：`docs/会话纪要_20261231_求职收口与开发路线.md`、`docs/阶段7.1技术方案.md` §6.5 / §九（Phase 1 规则路由，动态 replan 留 Phase 2）、2026-12-31 讨论结论。
> 范围：只改 `agent/task_replan.py`（+ `task_planner` 重置停止原因、`trace.py` 增一个事件、新增评测脚本）；不改主图结构、不改 `task_step_executor`、不改 BOUND、不改 `task_aggregate`、不改前端。

## 1. 目标与「跑通」定义

**问题**：`task_replan` 现在是纯规则路由（`completed / max_steps / step_failed / continue`），不调 LLM。规划是一次性的：某步检索结果为空/不相关时，后续步骤不会调整；原 plan 里多余的步骤照样执行；信息已够时也不会提前收尾。

**目标**：每步执行后，规则允许继续时，用一次 LLM 读取「用户任务 + 当前 plan + 已完成的 step_results」，输出**新的剩余步骤**（可替换、追加、跳过，或直接收尾）。已执行前缀冻结不动；程序负责拼接、重编号、截断与解析失败回退。

**质量约束（2026-12-31 评测后补充）**：
- 每步带 `purpose`（由 `task_planner` 生成）：说明这一步要拿到什么/为什么需要；replan 时一起给 LLM，避免它凭空重新理解任务意图（如否定“搜外网做对比”）。
- 改写许可：上一步结果**正常**（data 去空白后 ≥ `REPLAN_MIN_RESULT_CHARS=50` 字）时，**只接受 LLM 的 `stop`**，它的 `continue+改写` 一律忽略、按原计划走下一步；结果为空/很短（<50 字）才接受改写。

「跑通」必须同时满足：

- 每步执行后规则先判短路：`completed / max_steps / step_failed` 命中 → 直接收尾，**不调 LLM**；仅 `continue` 分支调一次 LLM。
- 一次 replan 最多 1 次 LLM 调用，`get_replan_route_key` 不调 LLM（只读 state 纯函数）。
- LLM 返回 `stop` → `plan_stop_reason="replan_stop"` 去汇总；返回新的 `remaining_steps` → `plan = plan[:current_step] + remaining_steps`，`step_id` 重编号 1..N，总长截断到 `max_plan_steps`，下一步由 `task_step_executor` 照常执行、照常过 BOUND。
- LLM 调用异常 / JSON 解析失败 / 输出结构不合法 / 工具名不在注册表 → **回退**：保留旧 plan 原样继续下一步（不终止任务）。
- `test/agent_replan_test.py` 全绿；原 `test/agent_plan_test.py` 全绿（按需补 mock）。
- `scripts/eval_replan.py` 用真实 DeepSeek 跑 6–8 条样本，记录「规则版 vs LLM 版」结果（停止原因、步数、LLM 调用次数、成本）与人工判定，不退化。

## 2. 图与状态

主图结构不变：

```text
task_planner → task_step_executor → task_replan ─conditional(get_replan_route_key)─┬→ task_step_executor（continue）
                                                                                    └→ task_aggregate（aggregate）→ memory_update
```

- `agent/state.py`：不加新字段。复用已有 `plan / current_step / step_results / plan_stop_reason / max_plan_steps`；`plan_stop_reason` 合法值新增 `"replan_stop"`（`state.py:135` 注释已预留）。
- `task_planner` 返回时新增 `StateField.PLAN_STOP_REASON: ""`：同一 session 走 PG 检查点会带上一轮的停止原因，必须每轮清零，否则路由键会误判。
- `task_replan` 节点写入：`plan`（仅 LLM 版改剩余并成功时）、`plan_stop_reason`（停止时写 `completed / max_steps / step_failed / replan_stop`）。

## 3. `task_replan` 节点设计

### 3.1 常量（`agent/task_replan.py` 顶部）

| 常量 | 值 | 含义 |
|------|----|------|
| `DEFAULT_MAX_PLAN_STEPS` | 5 | 与 `task_planner.py:29` 一致（已有） |
| `REPLAN_RESULT_MAX_CHARS` | 500 | 喂给 LLM 的每条已完成结果截断长度（字符）；截断处补「…（已截断）」标记；仅用于重规划判断，不交付用户 |
| `REPLAN_MAX_NEW_STEPS` | 5 | LLM 单次最多可返回的剩余步骤数硬上限；实际还受剩余预算 `max_plan_steps - current_step` 约束，超预算整份作废回退（见 §3.2 第 4 步） |
| `REPLAN_MIN_RESULT_CHARS` | 50 | 上一步结果去空白后长度 < 50 才视为「空/很短」并允许 LLM 改写剩余步骤 |

### 3.2 节点流程（`task_replan`）

1. 规则判定 `_evaluate_rules(state)` → `(route_key, stop_reason)`，规则与现状完全一致、优先级不变：
   - `not plan or current_step >= len(plan)` → `("aggregate", "completed")`
   - `current_step >= max_plan_steps` → `("aggregate", "max_steps")`
   - 最近一步 `success == False` → `("aggregate", "step_failed")`
   - 否则 `("continue", "")`
2. 规则为 `aggregate` → 写 `plan_stop_reason`，返回（不调 LLM）。
3. 规则为 `continue` → 调一次 `_llm_replan(state, model)`：
   - prompt 含：用户原始任务、可用工具列表（`list_tools()`，与 planner 同格式）、当前 plan（`step_id/description/purpose/tool/input`，标注已执行 / 待执行）、已完成 `step_results`（每条 data/error 截断到 500 字符）、`current_step`、`max_plan_steps`、剩余步数预算 `max_plan_steps - current_step`。
   - 调 `invoke_llm(messages, model=model, session_id=session_id, node_name="task_replan")`（走统一入口：重试/超时/记账；测试 patch `agent.task_replan.get_llm`）。
   - 模型输出严格 JSON：
     ```json
     {
       "action": "continue" | "stop",
       "remaining_steps": [
         {"description": "15~40 字", "purpose": "这一步要拿到什么、为什么需要", "tool": "rag_search | exa_search | tavily_search | null", "input": "查询文本"}
       ],
       "reason": "一句话说明这样调整的原因"
     }
     ```
   - 约束（写入 prompt）：已执行步骤不可重做/不可改；剩余步骤总数（含已执行）不超过 `max_plan_steps`；如需收尾可返回 `action="stop"`；工具只能取可用工具或 null；最后一步通常 tool=null 的汇总步骤；不需要调整时原样返回旧剩余步骤。
4. 解析与校验 `_parse_replan_json(raw, old_plan, current_step, max_steps)`：
   - 复用 `task_planner._normalize_step` 清洗单步（description/input 兜底、tool 空串→None）；`step_id` 程序重编号，不信 LLM 给的值；
   - `action == "stop"` → 返回 `stop`；
   - `action == "continue"` 且 `remaining_steps` 非空、条数 ≤ `min(REPLAN_MAX_NEW_STEPS, max_steps - current_step)`（剩余预算，保证「已执行前缀 + 新剩余」总长 ≤ `max_plan_steps`，不会丢尾部的汇总步）、每个 `tool` 为 None 或在 `list_tools()` 注册表内 → 返回新剩余列表；
   - 其余一切情况（非 JSON / 缺字段 / action 非法 / 工具名不合法 / 条数超限 / 异常）→ 返回 `None`（回退）；`action=="continue"` 但剩余为空也按回退处理（矛盾输出不采信）。
5. 应用结果：
   - `stop` → 返回 `{plan_stop_reason: "replan_stop"}`；
   - 新剩余 → 先看改写许可 `_has_rewrite_signal(state)`：上一步结果正常（≥ 50 字）→ 忽略改写，返回 `{plan: 原 plan}` 按原计划继续（trace 记 action=fallback + error 原因）；结果为空/很短 → `new_plan = plan[:current_step] + remaining`（长度已校验 ≤ `max_plan_steps`），重编号 `step_id` 1..N，返回 `{plan: new_plan}`；
   - 回退 → 返回 `{}`（旧 plan 原样继续下一步）。
6. trace：`trace.py` 新增 `trace_plan_replanned(trace_id, session_id, *, action, steps_before, steps_after, changed, latency_ms, error="")`；节点在有 `trace_id` 时写一条（回退也写，`error` 记原因）。

### 3.3 路由键（`get_replan_route_key`，纯函数、不调 LLM）

读 state 返回 `"continue"` / `"aggregate"`：

1. `plan_stop_reason == "replan_stop"` → `"aggregate"`；
2. 否则调用 `_evaluate_rules(state)` 取路由（覆盖 `completed / max_steps / step_failed / continue`）。

保证与节点写入一致：节点走 `aggregate` 必然写了 `plan_stop_reason`（规则三类或 `replan_stop`）；节点走 `continue` 时 `replan_stop` 不会出现，且新 plan 长度保证 `> current_step`（`current_step < max_plan_steps` 已由规则 2 保证）。

## 4. 边界与不做的事

- **失败即停保留**：`step_failed` 规则在 LLM 之前短路，LLM 无权对失败步骤做重试/补救（留待后续切片，本轮不做）。
- 不改已执行前缀、不回头重跑已完成步骤；不新增状态字段/数据库表；不持久化 replan 历史（trace JSONL 足够）。
- 新步骤不额外做安全预检，由 `task_step_executor` 现有 BOUND 检查（`agent/bound.py` `check_tool_call`）覆盖；解析阶段提前校验工具名是为了把「非法工具名导致整任务 step_failed」拦在回退路径里。
- 成本上限：每次 continue 最多 1 次 LLM 调用、总步数 ≤ `max_plan_steps`（默认 5）→ 单任务 replan 调用次数天然 ≤ max_steps。
- 不改 `task_aggregate` 配对逻辑（前缀冻结 + 位置一一对应保持不变）。
- 不做前端展示、不做 `metrics.py` 口径调整（`replan_stop` 自动进入 stop_reason 分布；success_rate 按 completed 计，面试口径需说明新增停止原因）。

## 5. 测试

### 5.1 mock 单测 `test/agent_replan_test.py`（新）

| 场景 | 期望 |
|------|------|
| 规则 completed / max_steps / step_failed | 路由 aggregate、写对应原因、断言 LLM 未被调用 |
| continue + LLM 返回改写剩余 | 返回新 plan = 前缀 + 新剩余，step_id 1..N 连续 |
| continue + LLM 返回条数超过剩余预算 `max_steps - current_step` | 整份回退旧 plan（不静默截断） |
| continue + LLM 返回 action=stop | 写 `replan_stop`；`get_replan_route_key` 返回 aggregate |
| continue + LLM 不改（原样） | plan 内容等价，继续 |
| 非法 JSON / 缺字段 / action 非法 / 工具名不在注册表 / 条数超限 / `invoke_llm` 抛异常 | 回退 `{}`，旧 plan 不变，trace error 非空 |
| `action=continue` 但剩余为空 | 回退 |
| 一次 replan 只调 1 次 LLM；`get_replan_route_key` 不调 LLM | 调用次数断言 |
| `task_planner` 重置 `plan_stop_reason` | 返回里含 `plan_stop_reason: ""` |
| planner 解析保留 `purpose` / 缺省补 `""` | `_parse_plan_json` 返回步骤含 purpose |
| replan prompt 展示每步 `purpose`；新剩余保留 purpose | prompt 含 purpose 文本；新 plan 步骤含 purpose |
| 上一步结果正常（≥50 字）+ LLM 改写 | 忽略改写：plan 不变、路由仍 continue、trace fallback+error |
| 上一步结果为空/很短 + LLM 改写 | 接受改写 |
| 上一步结果正常 + LLM stop | 接受 stop（写 replan_stop） |

### 5.2 回归

- `test/agent_plan_test.py` 补 `task_replan` continue 路径的 LLM mock（若有）；原有 7 条场景全过。
- `py_compile` + 相关离线回归中通过。

### 5.3 真实 DeepSeek 小评测 `scripts/eval_replan.py`（新）

- 样本：`eval_results/replan_eval/cases.json` **6–8 条**，每条含：
  ```json
  {
    "id": "case_empty_rag",
    "user_question": "帮我调研 ...",
    "plan": [{"step_id":1,"description":"...","tool":"rag_search","input":"..."}, ...],
    "step_results": [{"step_id":1,"description":"...","tool":"rag_search","success":true,"data":"...","error":""}],
    "current_step": 1,
    "max_plan_steps": 5,
    "expected": "rewrite | keep | stop | skip",
    "note": "人工预期说明"
  }
  ```
- 场景覆盖：① 结果为空/不相关应换关键词重写；② 结果已足够、无需改动（不应乱改）；③ 信息已够应提前收尾；④ 原 plan 有多余步骤应跳过；⑤ 原 plan 漏了汇总步骤应补齐；⑥ 剩余步骤正常不应乱改。
- 跑法：`PYTHONPATH=. uv run python scripts/eval_replan.py`（真实调 DeepSeek；需 `.env` key 与 PG 可用；记账走 `invoke_llm`）。
- 对每条 case 跑两版并落盘 `eval_results/replan_eval/run_<YYYYMMDD_HHMMSS>.json`：
  - 规则版：`_evaluate_rules` 决策（不调 LLM）；
  - LLM 版：真实 `task_replan` 节点决策（新剩余步骤 / stop / 回退）+ 调用次数 + token/费用（取自 LLM 返回的 usage 或 `llm_usage`）。
- 指标：停止原因（continue / completed / max_steps / step_failed / replan_stop）、最终 plan 步数、LLM 调用次数、单次成本（元）、人工逐条判定（符合 `expected` 与否）。
- 验收：跑一遍真实评测，输出 JSON + 终端摘要；记录两版结果与成本，人工确认 LLM 版在 6–8 条上符合预期且无明显变差。

## 6. 验收清单

- [ ] `test/agent_replan_test.py` 全绿（新增场景表全覆盖）
- [ ] `test/agent_plan_test.py` 全绿；`py_compile` 通过
- [ ] `scripts/eval_replan.py` 真实跑通，`eval_results/replan_eval/run_*.json` 落盘，两版结果与成本记录进 dev_log
- [ ] 代码旁注式注释 + 函数 docstring（`task_replan.py` 核心路径逐段旁注）
- [ ] 用户审 diff 后提交；更新 `docs/上次会话成果.md` 与待办
