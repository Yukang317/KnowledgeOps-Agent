"""路线 B 第一切片 · replan 动态重规划小评测（真实 DeepSeek）。

做什么：
  读 eval_results/replan_eval/cases.json（6–8 条样本），每条样本构造一个「规则允许 continue」
  的 MainState，分别跑：
    - 规则版：agent.task_replan._evaluate_rules（不调 LLM，不花钱）
    - LLM 版：真实 agent.task_replan.task_replan（调 1 次 DeepSeek，走 invoke_llm 记账）
  对比两版的决策，按样本的 expected 做机械初判，落盘 run_<ts>.json + 终端摘要供人工复核。

用法：
  cd personal_assistant
  PYTHONPATH=. uv run python scripts/eval_replan.py            # 跑全部样本
  PYTHONPATH=. uv run python scripts/eval_replan.py --id empty_rag_result   # 只跑一条
  # 需要 .env 里的 DeepSeek key 与 PG 可用（invoke_llm 记账/预算检查）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.llm_usage import today_cost  # noqa: E402
from agent.state import StateField  # noqa: E402
from agent.task_replan import _evaluate_rules, task_replan  # noqa: E402

EVAL_DIR = ROOT / "eval_results" / "replan_eval"
CASES_PATH = EVAL_DIR / "cases.json"


def _tuple_key(step: dict) -> tuple:
    """把 step 压成 (description, purpose, tool, input) 元组，便于比较剩余步骤是否改动。"""
    return (step.get("description", ""), step.get("purpose", ""), step.get("tool"), step.get("input", ""))


def build_state(case: dict) -> dict:
    """把样本 JSON 转成 task_replan 需要的 MainState 字典。"""
    return {
        StateField.SESSION_ID: f"eval-replan-{case['id']}",
        StateField.USER_QUESTION: case["user_question"],
        StateField.TRACE_ID: "",          # 评测不写 trace JSONL
        StateField.PLAN: [dict(s) for s in case["plan"]],
        StateField.CURRENT_STEP: case["current_step"],
        StateField.STEP_RESULTS: case["step_results"],
        StateField.MAX_PLAN_STEPS: case.get("max_plan_steps", 5),
        StateField.PLAN_STOP_REASON: "",
    }


def judge(expected: str, action: str, old_plan: list[dict], current_step: int,
          plan_after: list[dict]) -> tuple[str, str]:
    """按样本的 expected 做机械初判，返回 (judgement, 说明)。

    keep    → action=continue 且剩余步骤未改动
    stop    → action=stop
    skip    → action=stop（提前收尾）或 action=continue 且新 plan 剩余步数 < 旧剩余步数
    rewrite → action=continue 且剩余步骤有改动
    fallback 一律判 fail（LLM 输出不可用）
    """
    if action == "fallback":
        return "fail", "LLM 输出回退，未产生有效重规划"
    old_remaining = old_plan[current_step:]
    new_remaining = plan_after[current_step:] if plan_after else []
    changed = [_tuple_key(s) for s in new_remaining] != [_tuple_key(s) for s in old_remaining]

    if expected == "stop":
        ok = action == "stop"
    elif expected == "keep":
        ok = action == "continue" and not changed
    elif expected == "skip":
        ok = action == "stop" or (action == "continue" and len(new_remaining) < len(old_remaining))
    elif expected == "rewrite":
        ok = action == "continue" and changed
    else:
        return "manual", f"未知 expected={expected!r}，需人工判定"
    return ("pass" if ok else "fail"), f"expected={expected}, action={action}, " \
        f"旧剩余 {len(old_remaining)} 步 → 新剩余 {len(new_remaining)} 步, changed={changed}"


def run_case(case: dict) -> dict:
    """跑单条样本：规则版 + 真实 LLM 版，返回记录 dict。"""
    state = build_state(case)
    plan = state[StateField.PLAN]
    current_step = state[StateField.CURRENT_STEP]
    max_steps = state[StateField.MAX_PLAN_STEPS]

    # ① 规则版（不调 LLM）
    rule_route, rule_reason = _evaluate_rules(state)

    # ② LLM 版（真实 DeepSeek；task_replan 内部走 invoke_llm，1 次调用）
    cost_before = today_cost()       # 调前今日累计（元）；PG 不可用时返回 0.0
    t0 = time.monotonic()
    result = task_replan(state)
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    cost_after = today_cost()
    # 四舍五入到 6 位小数，避免浮点噪声
    cost_yuan = round(max(0.0, cost_after - cost_before), 6)

    stop_reason = result.get(StateField.PLAN_STOP_REASON, "")
    if stop_reason == "replan_stop":
        action = "stop"
    elif StateField.PLAN in result:
        action = "continue"
    else:
        action = "fallback"
    plan_after = result.get(StateField.PLAN, plan)

    judgement, judge_note = judge(case["expected"], action, plan, current_step, plan_after)
    return {
        "id": case["id"],
        "name_cn": case.get("name_cn", ""),
        "expected": case["expected"],
        "note": case.get("note", ""),
        "rule": {"route": rule_route, "stop_reason": rule_reason},
        "llm": {
            "action": action,
            "plan_after": plan_after,
            "stop_reason": stop_reason,
            "llm_calls": 1 if rule_route == "continue" else 0,
            "cost_yuan": cost_yuan,
            "latency_ms": elapsed_ms,
        },
        "judgement": judgement,
        "judge_note": judge_note,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="replan LLM 小评测")
    parser.add_argument("--id", default="", help="只跑指定 case id（默认全部）")
    parser.add_argument("--cases", default=str(CASES_PATH), help="样本 JSON 路径")
    args = parser.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.id:
        cases = [c for c in cases if c["id"] == args.id]
        if not cases:
            print(f"未找到 case: {args.id}")
            return 1

    records = []
    for case in cases:
        rec = run_case(case)
        records.append(rec)
        print(f"\n[{rec['judgement'].upper()}] {rec['name_cn'] or rec['id']}  (id={rec['id']}, 期望={rec['expected']})")
        print(f"      action={rec['llm']['action']} stop_reason={rec['llm']['stop_reason'] or '-'} "
              f"plan={len(rec['llm']['plan_after'])}步 耗时={rec['llm']['latency_ms']}ms "
              f"成本={rec['llm']['cost_yuan']:.6f}元")
        print(f"      判定: {rec['judge_note']}")
        print(f"      新 plan: " + " | ".join(
            f"{s.get('step_id')}.{s.get('description', '')}({s.get('tool')})"
            for s in rec["llm"]["plan_after"]
        ))

    summary = {
        "total": len(records),
        "llm_calls": sum(r["llm"]["llm_calls"] for r in records),
        "cost_yuan": round(sum(r["llm"]["cost_yuan"] for r in records), 6),
        "judgement": {
            "pass": sum(1 for r in records if r["judgement"] == "pass"),
            "fail": sum(1 for r in records if r["judgement"] == "fail"),
            "manual": sum(1 for r in records if r["judgement"] == "manual"),
        },
    }
    out = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "cases": records,
        "summary": summary,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"run_{out['timestamp']}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"  样本 {summary['total']} 条 | LLM 调用 {summary['llm_calls']} 次 | "
          f"总成本 {summary['cost_yuan']:.6f} 元 | "
          f"pass {summary['judgement']['pass']} / fail {summary['judgement']['fail']} / "
          f"manual {summary['judgement']['manual']}")
    print(f"  已落盘: {out_path}")
    print("=" * 60)
    return 0 if summary["judgement"]["fail"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
