# 问题解决报告：LLM 动态重规划把合理计划改坏（路线 B 第一切片）

**日期**：2026-12-31  
**范围**：路线 B 第一切片（`task_replan` 从规则路由升级为 LLM 动态重规划）  
**目的**：给自己日后回顾用——记录前因后果、问题是怎么暴露的、怎么一步步解决、最后还剩下什么没解决。不是面试答案，理解了自己就能讲出来。

---

## 一、一句话概括

我们给任务规划加了“每跑完一步，让 LLM 根据真实结果改写还没执行的步骤”。上线前用真实 DeepSeek 跑 8 条小评测时发现：**某一步结果明明正常、原计划剩余步骤也合理，LLM 却把它改坏了**（把“搜外网做行业对比”改成了“再查一次本地知识库”）。最后靠两招解决：① 给每一步加上 `purpose`（这一
步目的），让重规划 LLM 看到 planner 原本的意图；② 加程序规则——上一步结果正常（≥50 字）时只接受 LLM 说“提前收尾”，它想改写剩余步骤一律忽略，按原计划继续。

---

## 二、背景：这个功能本来是干嘛的

### 2.1 原来的任务规划流程

任务类问题走主图的 `task` 分支：

```text
task_planner（LLM 拆步骤）→ task_step_executor（执行一步）⇄ task_replan（决定继续还是去汇总）→ task_aggregate（汇总交付）
```

- `task_planner`：调 LLM 生成 `plan`（3 步左右，每步 `step_id/description/tool/input`）。
- `task_step_executor`：每次取 `plan[current_step]` 执行，结果追加到 `step_results`，`current_step += 1`。
- `task_replan`（本次改动前）：不调 LLM，纯规则——
  - 计划跑完（`current_step >= len(plan)`）→ `aggregate`，原因 `completed`
  - 超出步数上限（默认 5）→ `aggregate`，原因 `max_steps`
  - 上一步失败 → `aggregate`，原因 `step_failed`
  - 否则 → `continue`

### 2.2 路线 B 第一切片要做什么

把 `task_replan` 升级为“规则短路 + LLM 动态重规划”：

- 三条规则仍先判，命中就直接收尾，**不调 LLM**；
- 规则说 `continue` 时，调 1 次 LLM，让它看「用户任务 + 当前 plan + 已完成 step_results」，输出新的**剩余步骤**（可以替换、追加、跳过，或者返回 `action="stop"` 提前收尾）；
- **已执行的步骤前缀冻结不动**，LLM 只能改“还没执行的部分”；
- 程序负责拼接 `plan[:current_step] + remaining`、重编号 `step_id`、超预算回退、任何异常回退旧计划；
- 路由键 `get_replan_route_key` 保持纯函数（只读 state、不调 LLM），避免一次重规划花两次 LLM 调用。

规格和流程图在 `docs/路线B第一切片_LLM动态重规划_规格.md`、`docs/路线B第一切片_流程图.md`。这些机制本身都实现对了（单测 18 条一开始就全绿）。

---

## 三、问题是怎么暴露的：真实评测翻车

### 3.1 评测怎么搭的

为了验证“动态重规划到底有没有变好”，写了 `scripts/eval_replan.py` + 8 条固定样本 `eval_results/replan_eval/cases.json`。每条样本 = 固定状态（用户任务 + 预先写好的 3 步计划 + 第 1 步已执行的结果 + `current_step=1`），脚本只调一次 `task_replan`（真实 DeepSeek），看模型返回什么，再按 `expected` 机械判 pass/fail。

### 3.2 第一条翻车样本：`normal_proceed`

样本内容（`eval_results/replan_eval/cases.json`，已加 `name_cn`）：

- 用户任务：**帮我调研 Milvus 的父子块检索在本项目里怎么用的**
- 初始 3 步计划（手写的模拟输入，不是用户原话）：
  1. 查知识库父子块设计（`rag_search`） → 已执行，结果是项目里父子块设计的说明（59 字）
  2. **搜外网父子块最佳实践（`exa_search`）** → 未执行
  3. 汇总调研结论（`tool=null`） → 未执行
- 期望：`keep`（剩余步骤合理，原样保留）

模型实际返回：把第 2 步改成了「查项目内父子块的字段与检索实现细节」+ `rag_search`，第 3 步 input 也扩写了。

### 3.3 当时谁对谁错的讨论（重要的澄清点）

一开始我说“这是合理改写”，这个判断被用户否定了，理由很硬：

- 用户任务里的“**调研**”二字，合理拆法就是“查自己的（知识库）+ 搜行业已有的（外网）再对比”；
- 第 1 步已经查了项目自身设计，第 2 步“搜外网最佳实践”正好补上外部视角；
- 模型把它改成再查一遍本地知识库，等于把内外对比变成了只看自己，**把正确计划改弱了**。

后来还澄清了几个容易混的点：

1. **这个 plan 是谁写的？** 真实系统里是 `task_planner` 的 LLM 根据用户问题生成的；评测样本里是为了固定输入、不依赖 planner 随机性，把 plan 提前手写进了 `cases.json`。
2. **“已执行步骤不可改”怎么理解成“只能追加”？** 不是。规格写的是「剩余步骤可替换、追加、跳过、直接收尾，已执行前缀冻结」。第 1 步已执行所以不能动（代码里 `plan[:current_step]` 原样复制）；第 2、3 步未执行，属于“剩余部分”，按规格 LLM 可以改——所以模型改第 2 步并不违反代码规则，违反的是提示词里“剩余合理就必须原样返回”的软约束。
3. **是不是 LLM “不懂调研”？** 不能下定论（也可能它看重了“在本项目里怎么用”）。能确定的是：它没有理由地改了合理计划；根因在机制——**把“该不该改”完全交给 LLM 判断，提示词约束不可靠，且 replan 看不到 planner 拆步骤时的用意**。

---

## 四、解决过程（按时间顺序）

### 4.1 第一轮：调提示词（5/8 → 6/8，不稳定）

在重规划提示词里加了两条：简单问题结果已够就 `stop`；剩余合理必须一字不改地原样返回。
结果从 5/8 提高到 6/8，但同一批样本再跑行为会变（LLM 有随机性），剩下的 `normal_proceed` 依然会被改。说明只靠提示词压不住。

### 4.2 讨论出的两个真正修法

- **做法 3（补充信息）**：`plan` 每一步不止有 `description/tool/input`，再加一个 `purpose`——由 `task_planner` 生成时写清“这一步要拿到什么、为什么需要”（比如“搜外网行业最佳实践，与第 1 步查本项目形成对比”）。重规划时每步的 `purpose` 都给 LLM 看，它就不容易凭空否定原计划。
- **做法 1（程序控制改写权限）**：不让 LLM 自由决定“改不改”。
  - 这里踩过一个概念坑：最初的“做法 1a：结果正常就不调 LLM”会导致 **LLM 的 `stop`（提前收尾）在正常路径永远用不上**——因为 `task_replan` 靠规则先判，正常结果每一步规则都返回 `continue`，原计划跑完直接 `completed` 去汇总，根本没机会进 LLM；但 `enough_stop` 这类“结果正常但信息已够”的场景就废了。
  - 所以改成 **做法 1b**：每步照常调 LLM；它说 `stop` **仍接受**；它说 `continue` 想改写剩余步骤时，程序先检查上一步结果——
    - 结果为空或很短 → 认为“没查到有效信息”，接受改写；
    - 结果正常 → 忽略改写，返回原 `plan`，按原计划继续下一步。

### 4.3 落地做法 3：`purpose` 字段

- `agent/task_planner.py:46`：规划提示词新增规则“每步必须写 purpose（15~30 字）：这一步要拿到什么信息、为什么需要它”；输出 JSON 示例里加了 `"purpose"` 字段。
- `agent/task_planner.py:88-89`：`_normalize_step` 提取 `purpose`（没用 `.strip()` 后为空就留空串，兼容旧输出/旧检查点）。
- `agent/task_planner.py:109`：返回的 step dict 增加 `"purpose"`。
- `agent/task_replan.py:53-54`：重规划提示词第 5、6 条明确“以每步 purpose 和用户原始任务为准，不能因为用不到就否定某一步的 purpose（例如搜外网做行业对比是‘调研’需求的一部分）”。
- `agent/task_replan.py:129-132`：拼给 LLM 的计划文本里每步带上 `purpose`。
- 新剩余步骤的 `purpose` 也会被 `_normalize_step` 保留，并参与 `changed` 比较（`agent/task_replan.py:401-405`）。

### 4.4 落地做法 1b：结果正常时忽略改写

核心代码（`agent/task_replan.py`）：

```python
# agent/task_replan.py:39-40（真实代码）
# 结果长度低于该值（去空白后）视为「空/很短」，才允许 LLM 改写剩余步骤；正常结果只接受 stop
REPLAN_MIN_RESULT_CHARS = 50
```

```python
# agent/task_replan.py:291-299（真实代码，_has_rewrite_signal 的主体）
step_results = state.get(StateField.STEP_RESULTS, [])
if not step_results:
    return False, "无执行结果"
last = step_results[-1]
data = str(last.get("data", "") or "").strip()
if len(data) < REPLAN_MIN_RESULT_CHARS:
    # 此刻的值例：data="未找到相关内容。"（8 字 < 50）→ 允许改写
    return True, ""
return False, f"上一步结果正常（{len(data)} 字 ≥ {REPLAN_MIN_RESULT_CHARS}），忽略改写"
```

节点里在应用 `continue` 改写前检查（`agent/task_replan.py:382-393`）：不允许改写时写一条 trace（`action="fallback"`，`error` 写原因），返回原 `plan`（内容没变），路由键看到 plan 还在继续就 `continue` 到原计划下一步；`stop` 分支在前面（`agent/task_replan.py:370` 左右），不受这条限制。

**50 这个数字的来源（要记住，别当成定论）**：之前讨论只说过“结果为空/很短/重复”可以作为允许改写的信号，**没有定过具体数字**；50 是 AI 实现时自己拍的默认值，判断的是“上一步工具返回的文字去掉空格后的字数”。优点是简单、零成本；局限是它只判断“有没有内容”，不判断“内容相关不相关”——一段 55 字但答非所问的结果也会被当成正常。

### 4.5 落地过程中的一个坑

门控忽略改写时一开始 `return {}`（像其他回退一样“什么都不改”）。结果评测脚本判断 action 的逻辑只看返回值：

- 有 `plan_stop_reason=="replan_stop"` → `stop`
- 返回值里有 `plan` → `continue`
- 其他情况 → `fallback`

返回 `{}` 被脚本当成 `fallback`，把所有“正常结果保持原计划”的样本全判失败（一轮从 6/8 掉到 3/8）。排查后改成 `return {StateField.PLAN: plan}`（把原 plan 写回，内容不变），脚本才正确识别为 `continue`+未改动。

### 4.6 样本和判定的两次调整（要诚实说明原因）

- `missing_summary_add`（原 plan 缺 `tool=null` 的汇总步骤，期望 `rewrite` 补上）改名为 `no_summary_step_keep`、期望改 `keep`：因为 `completed` 后本来就会进 `task_aggregate` 统一汇总，plan 里不一定需要单独汇总步；而且第 1 步结果 51 字（正常），按 1b 本来也不允许改写。
- `expected="skip"` 的判定放宽为“`stop` 也算通过”：提前收尾比跳过重复步骤更省，合理。

---

## 五、最终结果（3 轮真实 DeepSeek 评测）

每轮 8 条样本、每条 1 次 DeepSeek 调用，单轮成本约 0.026–0.031 元。报告在 `eval_results/replan_eval/run_20261231_182729.json`、`..._182811.json`、`..._182850.json`。

| 样本（`name_cn`） | 期望 | 第1轮 | 第2轮 | 第3轮 | 说明 |
|---|---|---|---|---|---|
| 知识库检索为空 | rewrite | ✓ | ✓ | ✗ | 结果只有 8 字，允许改写；第 3 轮模型自己没改（模型偶发） |
| 信息够且剩余合理 | keep | ✓ | ✓ | ✓ | 稳定 |
| 简单问题已答够 | stop | ✓ | ✓ | ✓ | 稳定 |
| 剩余步骤有重复检索 | skip | ✗ | ✗ | ✗ | 结果 55 字属正常 → 不允许改写 → 保留含重复步骤的原计划（已知取舍） |
| 原 plan 缺汇总步骤 | keep | ✓ | ✓ | ✓ | 稳定 |
| 正常调研（本项目+外网对比） | keep | ✓ | ✓ | ✓ | **最初翻车样本，门控后稳定** |
| 外网搜索返回空 | rewrite | ✓ | ✓ | ✓ | 稳定 |
| 单一事实问题已答出 | stop | ✓ | ✓ | ✓ | 稳定 |

**单元测试**：`test/agent_replan_test.py` 32/32 通过（规则短路、改写、预算、收尾、各种回退、purpose、改写许可、trace、异常兜底）；`test/agent_plan_test.py` 7/7；相关回测全过。

**合并情况**：`feature/b-replan-llm` 已合并到 `main`（合并提交 `c7c5cc2`），未推送远端。

---

## 六、遗留问题与后续可做的事

1. **`redundant_skip` 样本 0/3（核心遗留）**：现在的规则是“结果正常（≥50 字）不允许改写”，所以即使剩余步骤里有明显重复检索也删不掉（只能靠 LLM 说 `stop` 提前收尾，若模型说 continue 则原计划照跑）。要支持它，需要在程序侧单独识别“剩余步骤与已完成步骤重复”，把这种作为允许改写的第二个信号。目前决定先冻结、接受取舍，以后再开。
2. **50 字阈值是启发式**：由 AI 临时拍板，用户未拍板。可能的优化方向：换阈值；加关键词判断（“未找到/无结果/报错”等）；看结果长度 + 相关性；甚至加一次轻量 LLM 判断。要改先想清楚“什么算没拿到有效信息”。
3. **`empty_rag_result` 2/3**：第三轮模型面对空结果仍选择不改计划，属模型不稳定，不是程序 bug。
4. **可选的额外优化**：重规划 LLM 多次采样/调低温度；把 planner 拆步骤时的更多意图信息带到 replan；对 `changed` 做前端展示。
5. **分支未推送**到 GitHub（按约定只合并不推送）。

---

## 七、回顾自测题（自己讲得出就算理解）

1. 原来的 `task_replan` 做什么？路线 B 第一切片改了哪三个地方？
2. `normal_proceed` 样本的用户问题、原 3 步计划、第 1 步结果是什么？模型改坏了哪一步？为什么说它改坏了？
3. “已执行前缀冻结”和“剩余可改写”的边界在哪？代码里是哪一行保证的？
4. 为什么一开始只靠提示词“剩余合理就原样返回”不够？
5. 做法 1a（正常不调 LLM）有什么坑？为什么改成 1b？
6. 50 字数门槛是谁定的、判断的是什么？它漏掉了什么情况？
7. 为什么门控忽略改写要返回原 `plan` 而不是 `{}`？
8. 目前 `redundant_skip` 为什么过不了？要修需要加什么？
9. 评测脚本怎么工作：输入是什么、只测了哪个节点、JSON 里每一层字段是什么意思？
10. 3 轮评测的结论：哪些稳定了、哪些是已知取舍、哪些是模型偶发？

---

## 八、相关文件索引

| 文件 | 作用 |
|---|---|
| `docs/路线B第一切片_LLM动态重规划_规格.md` | 功能规格：目标、常量、节点流程、边界、验收 |
| `docs/路线B第一切片_流程图.md` / `.html` | 6 张 Mermaid 流程图（含 purpose、改写许可） |
| `scripts/eval_replan.py` | 真实 LLM 小评测脚本，输出 `eval_results/replan_eval/run_<时间>.json` |
| `eval_results/replan_eval/cases.json` | 8 条样本（带 `name_cn` 中文名、`expected`、`note`） |
| `eval_results/replan_eval/run_20261231_1827*.json` 等 | 3 轮最终评测报告 |
| `agent/task_replan.py` | 核心实现（规则短路、prompt、解析校验、改写许可、路由键） |
| `agent/task_planner.py` | planner 生成 `purpose`、`_normalize_step` 保留 `purpose` |
| `agent/trace.py` | `trace_plan_replanned` 事件（action / changed / error 等） |
| `test/agent_replan_test.py` | 32 条 mock 单测 |
| `dev_log/261231_路线B_LLM动态重规划第一切片.md` | 过程日志与数字记录 |

---

## 附录：给未来自己的复习入口（2026-12-31 会话结尾）

这次的问题很典型、值得回顾：**功能机制都写对了，却在真实模型评测里发现“模型会把合理计划改坏”**。

复习顺序建议：

1. 先读 **第一节**（一句话概括）和 **第三节**（问题怎么暴露的：`normal_proceed` 样本里模型把“搜外网做对比”改成“再查本地知识库”）——建立画面感。
2. 再读 **第六节**（遗留问题）：`redundant_skip` 样本 0/3、50 字阈值是临时默认值、`empty_rag_result` 模型偶发。
3. **第四、五节**（解决过程与评测结果）不用一次读完，回顾时按需翻。
4. **第七节的 10 道自测题**用来检查自己是否真理解，不用背，能用自己的话讲出来就行。
5. 遇到看不懂的术语（前缀冻结、purpose、改写许可、评测样本 expected）就回到对应小节看样例，不要硬扛。

对应的代码与评测文件都在 **第八节文件索引**里；分支已合并到 `main`（`c7c5cc2`），报告本身是 `4679a70`。
