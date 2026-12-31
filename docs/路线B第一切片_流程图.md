# 路线 B 第一切片 · LLM 动态重规划 · 流程图与函数调用图

> 对应规格：`docs/路线B第一切片_LLM动态重规划_规格.md`（2026-12-31）
> 图用 Mermaid 写在 Markdown 里（GitHub / VS Code / Typora 可直接渲染）；同目录 `路线B第一切片_流程图.html` 可用浏览器打开（需联网加载 Mermaid 脚本）。

## 图 1 · 主图流程（task 分支，节点级）

```mermaid
flowchart TD
    START([START]) --> LC[load_context] --> IR[intent_route]
    IR -->|intent=task| TP["task_planner<br/>生成 plan<br/>重置 plan_stop_reason ＝ ''"]
    TP --> SE["task_step_executor<br/>取 plan[current_step]<br/>BOUND 检查 → 调工具 → 追加 step_results<br/>current_step += 1"]
    SE --> RP["task_replan 节点<br/>① 规则短路<br/>② 未短路 → 调 1 次 LLM 重规划"]
    RP -->|"写 plan_stop_reason<br/>或写新 plan"| RK{"get_replan_route_key(state)<br/>纯函数 · 不调 LLM"}
    RK -->|continue| SE
    RK -->|aggregate| AG["task_aggregate<br/>按位置 zip(plan, step_results) 汇总"] --> MU[memory_update] --> END([END])
```

**重点细节**：`task_replan` 节点先跑（可能调 LLM、改 state），`get_replan_route_key` 后跑（纯读 state）；两者都写在同一位置，互为配套。

## 图 2 · `task_replan` 节点内部流程（核心决策）

```mermaid
flowchart TD
    A([进入 task_replan]) --> B{规则 1<br/>plan 为空 或<br/>current_step >= len(plan)?}
    B -->|是| B1["返回 {plan_stop_reason: 'completed'}<br/>不调 LLM"]
    B -->|否| C{规则 2<br/>current_step >= max_plan_steps?}
    C -->|是| C1["返回 {plan_stop_reason: 'max_steps'}<br/>不调 LLM"]
    C -->|否| D{规则 3<br/>最近一步 success == False?}
    D -->|是| D1["返回 {plan_stop_reason: 'step_failed'}<br/>不调 LLM"]
    D -->|否| E["调 LLM 1 次<br/>invoke_llm(messages, node_name='task_replan')<br/>输入：问题 + 当前 plan + 截断后的 step_results<br/>+ 剩余预算 max_steps - current_step"]
    E --> F{调用异常 /<br/>JSON 解析失败?}
    F -->|是| R1["回退：返回 {}<br/>旧 plan 原样继续"]
    F -->|否| G{"action == 'stop'?"}
    G -->|是| S1["返回 {plan_stop_reason: 'replan_stop'}<br/>路由键 → aggregate"]
    G -->|否| H{"action == 'continue' 且<br/>1 ≤ len(remaining) ≤ min(5, max_steps-current_step)<br/>且每个 tool ∈ 注册表 或 null?"}
    H -->|否| R1
    H -->|是| S2{"_has_rewrite_signal：<br/>上一步结果为空/很短（<50 字）?"}
    S2 -->|是| J["新 plan = plan[:current_step] + remaining<br/>step_id 重编号 1..N<br/>返回 {plan: new_plan}<br/>路由键 → continue"]
    S2 -->|否（结果正常）| R1
```

## 图 3 · 函数调用关系图

```mermaid
flowchart LR
    subgraph MAIN["agent/main_graph.py（不改结构）"]
        TP[task_planner]
        ET["add_edge<br/>task_step_executor → task_replan"]
        AC["add_conditional_edges<br/>get_replan_route_key"]
    end
    subgraph REPLAN["agent/task_replan.py（主要改动）"]
        TR["task_replan(state, config)"]
        ER["_evaluate_rules(state)<br/>纯规则：completed/max_steps/step_failed/continue"]
        LR["_llm_replan(state, model)<br/>组装 prompt → 调 LLM → 解析"]
        BM["build_replan_messages(...)<br/>拼 System/Human 消息"]
        PR["_parse_replan_json(raw, plan, current_step, max_steps)<br/>清洗 + 校验 + 重编号"]
        HS["_has_rewrite_signal(state)<br/>结果正常→忽略改写<br/>空/很短(<50字)→接受改写"]
        RK["get_replan_route_key(state)<br/>读 plan_stop_reason<br/>否则调 _evaluate_rules"]
        TR --> ER
        TR --> LR --> BM
        TR --> HS
        LR --> PR
        RK --> ER
    end
    subgraph DEP["依赖（复用，不改）"]
        NS["task_planner._normalize_step<br/>单步 dict 清洗"]
        LT["tools.registry.list_tools<br/>可用工具白名单"]
        IL["llm_setting.invoke_llm<br/>重试+超时+记账"]
        GL["llm_setting.get_llm"]
        TZ["trace.trace_plan_replanned<br/>新增事件"]
    end
    PR --> NS
    PR --> LT
    LR --> GL
    LR --> IL
    TR --> TZ
    TP -->|"新增返回字段<br/>plan_stop_reason: ''"| TR
    ET --> TR
    TR -.->|"写 state: plan / plan_stop_reason"| AC
    AC --> RK
```

## 图 4 · 一次「继续 + 改写剩余步骤」的时序图

```mermaid
sequenceDiagram
    participant G as LangGraph 主图
    participant TP as task_planner
    participant SE as task_step_executor
    participant RP as task_replan
    participant LLM as DeepSeek (invoke_llm)
    participant RK as get_replan_route_key
    participant AG as task_aggregate

    G->>TP: state（user_question 等）
    TP-->>G: plan=[步骤1,步骤2,步骤3], current_step=0, step_results=[], plan_stop_reason=""
    G->>SE: 执行 plan[0]（过 BOUND，调工具）
    SE-->>G: step_results=[r1], current_step=1
    G->>RP: 进入 task_replan
    RP->>RP: _evaluate_rules → continue（3 条规则都没命中）
    RP->>LLM: build_replan_messages → invoke_llm（1 次）
    LLM-->>RP: {"action":"continue","remaining_steps":[新步骤A,新步骤B],"reason":"..."}
    RP->>RP: _parse_replan_json 校验通过，重编号
    RP-->>G: plan=[步骤1, 新步骤A, 新步骤B], current_step=1
    G->>RK: get_replan_route_key(state)
    RK-->>G: "continue"（纯读 state，不再调 LLM）
    G->>SE: 执行 plan[1] = 新步骤A ...
    Note over G,AG: 循环直到规则命中或 LLM 返回 stop → plan_stop_reason 写入 → aggregate
    G->>AG: 汇总（plan 与 step_results 仍按位置一一对应：前缀冻结保证）
```

## 图 5 · 解析校验清单（`_parse_replan_json` 的判定顺序）

```mermaid
flowchart LR
    X[LLM 原始文本] --> P1{是合法 JSON 且<br/>是 dict?}
    P1 -->|否| FB[返回 None → 回退旧 plan]
    P1 -->|是| P2{action == 'stop'?}
    P2 -->|是| ST[返回 stop → replan_stop]
    P2 -->|否| P3{"action == 'continue' 且<br/>remaining_steps 是 list 且非空?"}
    P3 -->|否| FB
    P3 -->|是| P4{"条数 ≤ min(5, max_steps - current_step)?"}
    P4 -->|否| FB
    P4 -->|是| P5{"每项 _normalize_step 后非空且<br/>tool ∈ list_tools() 或 null?"}
    P5 -->|否| FB
    P5 -->|是| OK["重编号 1..N<br/>拼接 plan[:current_step] + remaining"]
```

**图 5 中 P5 节点说明**：「每项 `_normalize_step` 后非空且 `tool ∈ list_tools()` 或 null」

- `_normalize_step(raw_step, fallback_index)`（`agent/task_planner.py:66`）：把 LLM 返回的单个步骤 dict 清洗成标准结构 `{step_id, description, tool, input}`；输入不是 dict，或 `description` / `input` 去掉首尾空格后都为空 → 返回 `None`（这一项「空」了）。
- 「非空」= 清洗后返回的不是 `None`。
- `list_tools()`（`agent/tools/registry.py:126`）：返回已实现工具的列表 `[{"name": "rag_search", "description": "..."}, ...]`，只含 `func` 不为 `None` 的可用工具。
- 「`tool ∈ list_tools()` 或 null」= 该步骤的 `tool` 字段必须是 `None`（纯汇总步骤，不调工具），或者是 `list_tools()` 里存在的工具名（如 `rag_search`）。LLM 编造了注册表里没有的工具名（如 `google_search`）→ 整份新剩余作废，回退旧 plan。
- 为什么：`task_step_executor` 拿到不存在的工具名会在 `get_tool` / `get_tool_bound` 处失败 → 该步 `success=False` → 规则 3 触发 `step_failed` 直接终止任务；所以提前在解析层拦掉，退化为「按旧计划继续」。

## 图 6 · 路由键判定（`get_replan_route_key`）

```mermaid
flowchart TD
    K([进入 get_replan_route_key]) --> K1{"state.plan_stop_reason == 'replan_stop'?"}
    K1 -->|是| AGG["返回 'aggregate'"]
    K1 -->|否| K2["调用 _evaluate_rules(state)"]
    K2 --> K3{"规则结果?"}
    K3 -->|aggregate| AGG
    K3 -->|continue| CON["返回 'continue'"]
```

**为什么这样设计**：`task_replan` 节点与条件边函数在一次循环里各被调用一次（`agent/main_graph.py:68-73`）。若两边都调 LLM，一次 replan 会花两次调用且结果可能不一致；现在 LLM 只在节点里调 1 次，路由键只读节点写回的 state。
