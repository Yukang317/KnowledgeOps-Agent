"""
agent/metrics.py — Trace 指标聚合（阶段 7.3）

从 logs/agent_trace.jsonl 读取结构化打点，聚合为监控页 / API 可用的指标。

数据流：
  trace.py 各节点打点 → logs/agent_trace.jsonl
    → metrics.py 解析聚合
      → app.py GET /api/metrics
        → static/monitor.html 展示

与 trace.py 的关系：
  - trace.py 负责「写入」单行 JSON 事件
  - metrics.py 负责「读取 + 统计」，不重复写日志
"""

from __future__ import annotations

import json
# 自动统计字词数的字典。不用关心 key 是否存在，不存在时会自动创建的字典。
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

# 复用 trace 模块里定义好的日志路径，保证读写同一份文件
from agent.trace import TRACE_LOG_PATH


# ── 底层读取 ──────────────────────────────────────────────────

def load_trace_events() -> list[dict[str, Any]]:
    """读取 JSONL 全部事件行，解析为 dict 列表。

    Returns:
        按文件顺序排列的事件列表；文件不存在或为空时返回 []。
    """
    # 日志文件还没产生过（例如全新环境、还没跑过 Graph）
    if not TRACE_LOG_PATH.exists():
        return []

    # # ·splitlines()→['{第1行json}','{第2行json}','{第3行json}'] ←切成列表
    # lines = TRACE_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    events: list[dict[str, Any]] = []
    with TRACE_LOG_PATH.open("r", encoding="utf-8") as f:   # 逐行迭代，不再一次性 read_text
        for line in f:              # 每次只读一行，内存占用从「整个文件」降到「一行 + 结果列表」。
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # 单行损坏不影响整文件统计，跳过即可
                continue
    return events


def group_events_by_trace_id(
    events: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """按 trace_id 把事件分组，方便还原「一次 Graph 调用」的完整生命周期。

    Args:
        events: load_trace_events() 的返回值

    Returns:
        {trace_id: [event, ...]}，每个 trace 内事件保持原文件顺序。
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        trace_id = ev.get("trace_id")
        if trace_id:
            grouped[trace_id].append(ev)
    return dict(grouped)
    # {
    #     "run_001": [
    #         {"trace_id": "run_001", "event": "graph_start", "timestamp": "10:00:00"},
    #         {"trace_id": "run_001", "event": "node_start",
    #         {"trace_id": "run_001", "event": "node_end",
    #         {"trace_id": "run_001", "event": "11m_call",
    #     ],
    #     "run_002": [
    #         {"trace_id": "run_002", "event": "graph_start", "timestamp": "10:01:00"},
    #         {"trace_id": "run_002", "event": "node_start", "node": "welcome_message"},
    #     ],
    # }

# ── 概览指标（所有意图）────────────────────────────────────────

def compute_overview_stats(
    events: list[dict[str, Any]],
    *,
    recent_limit: int = 20,
) -> dict[str, Any]:
    """计算全局运行概览：总次数、错误率、平均延迟、意图分布、最近 N 次运行摘要。

    统计口径：
      - 「一次运行」= 有 run_end 事件的 trace_id
      - 错误 = run_end.data.error 非空
      - 延迟 = run_end.latency_ms（整轮 Graph 耗时，毫秒）

    Args:
        events: 全量事件列表
        recent_limit: 最近多少条 run_end 写入 recent_runs

    Returns:
        可直接 JSON 序列化的 dict
    """
    # 1. 按 trace_id 把事件分组
    grouped = group_events_by_trace_id(events)


    run_ends: list[dict[str, Any]] = []
    intent_counter: Counter[str] = Counter()
    latencies: list[int] = []
    error_count = 0


    for trace_id, trace_events in grouped.items():
        # 每个 trace 事件列表只取最后一个 run_end（正常情况只有一个）
        end_ev = next((e for e in reversed(trace_events) if e.get("event") == "run_end"), None)
        if end_ev is None:
            continue

        run_ends.append({"trace_id": trace_id, **end_ev})
        data = end_ev.get("data") or {}
        intent = data.get("intent") or "unknown"    # 任务类型
        intent_counter[intent] += 1

        latency = end_ev.get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(int(latency))

        if data.get("error"):
            error_count += 1

    total_runs = len(run_ends)
    avg_latency = round(sum(latencies) / len(latencies)) if latencies else 0    # 算平均值

    # 最近 N 次：按 timestamp 倒序
    run_ends.sort(key=lambda e: e.get("timestamp") or "", reverse=True)
    recent_runs: list[dict[str, Any]] = []
    for ev in run_ends[:recent_limit]:
        data = ev.get("data") or {}
        recent_runs.append({
            "trace_id": ev.get("trace_id"),
            "timestamp": ev.get("timestamp"),
            "intent": data.get("intent", ""),
            "target_tool": data.get("target_tool", ""),
            "latency_ms": ev.get("latency_ms"),
            "error": data.get("error", ""),
            "question_preview": _find_question_preview(grouped.get(ev["trace_id"], [])),
        })
    
    return {
        "total_runs": total_runs,
        "error_count": error_count,
        "error_rate": round(error_count / total_runs, 3) if total_runs else 0.0,
        "avg_latency_ms": avg_latency,
        "intent_distribution": dict(intent_counter),
        "recent_runs": recent_runs,
    }


def _find_question_preview(trace_events: list[dict[str, Any]]) -> str:
    """从同一 trace 的 run_start 事件里取问题预览。"""
    for ev in trace_events:
        if ev.get("event") == "run_start":
            return (ev.get("data") or {}).get("question_preview", "")
    return ""



# ── Planning 专项指标（阶段 7.1 trace 扩展）────────────────────


def compute_planning_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    """计算 task 意图 Plan-and-Execute 的专项指标。

    依赖 trace 事件链：
      plan_created → plan_step_execute × N → plan_aggregate → run_end

    指标定义：
      - total_plans: plan_created 事件数（= 发起规划的次数）
      - success_rate: plan_aggregate.plan_stop_reason == "completed" 的比例
      - avg_steps: plan_aggregate.steps_completed 的均值
      - avg_step_latency_ms: plan_step_execute.latency_ms 的均值
      - stop_reason_distribution: 各 plan_stop_reason 计数
      - recent_plans: 最近 N 次 plan_created 摘要
    
    Args:
        events: 全量事件列表

    Returns:
        planning 指标 dict；无规划记录时各值为 0 / 空 dict
    """
    # 计数器：一共发起了多少次规划（每触发一次 task 意图就 +1）
    plan_created_count = 0
    # 收集所有 plan_aggregate 事件里的 data 字段，每个代表一次规划结束的总结
    aggregates: list[dict[str, Any]] = []
    # 收集每一步 plan_step_execute 的耗时（毫秒），后面算平均
    step_latencies: list[int] = []
    # 统计各种「停止原因」分别出现了几次，例如 completed=5, timeout=2
    stop_reason_counter: Counter[str] = Counter()

    # ── 第一遍扫描：按事件类型分类收集数据 ──
    for ev in events:
        event_type = ev.get("event")    # 事件类型
        data = ev.get("data") or {}     # 事件携带的附加数据

        if event_type == "plan_created":
            # 计划创建
            plan_created_count += 1
        
        elif event_type == "plan_aggregate":
            # 规划执行完毕后的总结事件：记录一共执行了几步、为什么停了
            aggregates.append(data)
            reason = data.get("plan_stop_reason") or "unknown"  # 停止原因，取不到就标 unknown
            stop_reason_counter[reason] += 1                     # Counter 自动统计每种原因次数
        
        elif event_type == "plan_step_execute":
            # 每一步执行的事件：记录这一步花了多少毫秒
            latency = ev.get("latency_ms")
            # 必须是有效数字且 > 0 才算（排除 None、负数等异常值）
            if isinstance(latency, (int, float)) and latency > 0:
                step_latencies.append(int(latency))
    
    # ── 第二遍计算：基于收集到的 aggregates 做统计 ──
    # 数一数有多少次规划是正常完成的（stop_reason == "completed"）
    completed = sum(
        1 for a in aggregates if a.get("plan_stop_reason") == "completed"
    )
    # 有总结事件的规划总数（= 真正跑完了的规划数）
    total_aggregates = len(aggregates)
    # 从每个 aggregate 里取出 steps_completed（该次规划实际执行了几步）
    steps_list = [
        int(a["steps_completed"])
        for a in aggregates
        if isinstance(a.get("steps_completed"), (int, float)) # 只取有效数字
    ]

    # 组装返回结果
    return {
        # 总共发起规划的次数
        "total_plans": plan_created_count,
        # 正常完成的次数
        "completed_plans": completed,
        # 成功率 = 完成 / 总数，保留 3 位小数；没有数据就是 0.0（避免除以 0）
        "success_rate": round(completed / total_aggregates, 3) if total_aggregates else 0.0,
        # 平均每次规划执行了几步，保留 1 位小数
        "avg_steps": round(sum(steps_list) / len(steps_list), 1) if steps_list else 0.0,
        # 平均每一步耗时（毫秒）
        "avg_step_latency_ms": round(sum(step_latencies) / len(step_latencies)) if step_latencies else 0,
        # 各停止原因的分布：{"completed": 5, "timeout": 2, "user_abort": 1}
        "stop_reason_distribution": dict(stop_reason_counter),
    }


# ── 对外统一入口（app.py 调用）──────────────────────────────────

def get_metrics_summary(*, recent_runs: int = 20) -> dict[str, Any]:
    """聚合全部指标，供 GET /api/metrics 直接返回。

    Args:
        recent_runs: 最近多少条 run_end 写入 recent_runs
    
    Returns:
        {
          "generated_at": ISO8601,
          "trace_log": 日志文件路径字符串,
          "event_count": 事件总数,
          "overview": compute_overview_stats(...),
          "planning": compute_planning_stats(...),
        }
    """
    events = load_trace_events()
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace_log": str(TRACE_LOG_PATH),
        "event_count": len(events),
        "overview": compute_overview_stats(events, recent_limit=recent_runs),
        "planning": compute_planning_stats(events),
    }