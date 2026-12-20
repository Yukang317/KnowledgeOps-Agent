#!/usr/bin/env python3
"""分析 feishu-bot 聊天数据，为「发送窗口该设多大」提供真实依据。

读 /root/assistant/feishu-bot/data/*.jsonl，统计并打印：
  1. 每天消息条数（均值 / 中位数 / P95 / 最大）
  2. 每条消息字符数（均值 / 中位数 / P95 / 最大）
  3. 不同窗口大小（20/40/60/100/200 条）对应的字符数估算
  4. 最近 N 条消息覆盖的天数（判断「窗口够不够聊满一天」）

为什么写它：MAX_HISTORY=20 是拍脑袋定的。瓶颈其实是「总 token 数」而非「条数」，
闲聊每条内容短，20 条可能远没到 64K 上限。用真实数据算一下，才知道 20 是不是太小。

用法（在 personal_assistant 目录下）：
    .venv/bin/python scripts/analyze_chat.py
"""

import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CHAT_DATA = Path('/root/assistant/feishu-bot/data')
TZ = ZoneInfo('Asia/Shanghai')

# DeepSeek-chat 上下文上限（64K token）
CONTEXT_LIMIT = 64 * 1024
# 一天多少毫秒
DAY_MS = 86400000


def load_messages() -> tuple[list[dict], int]:
    """读全部 jsonl，返回 (真实聊天消息列表, summary 行数)。

    消息按 ts 升序排好。role=="summary" 的行不算聊天消息——
    index.mjs 里 summary 单独插入上下文，不占 MAX_HISTORY 的条数窗口。
    """
    msgs = []
    n_summary = 0
    for f in sorted(CHAT_DATA.glob('*.jsonl')):
        with f.open(encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                m = json.loads(line)
                if m.get('role') == 'summary':
                    n_summary += 1
                    continue
                msgs.append(m)
    msgs.sort(key=lambda m: m['ts'])
    return msgs, n_summary


def day_of(ts_ms: int) -> str:
    """毫秒时间戳 → 北京时间的日期字符串 'YYYY-MM-DD'。"""
    return datetime.fromtimestamp(ts_ms / 1000, TZ).strftime('%Y-%m-%d')


def percentile(values: list[float], p: float) -> float:
    """第 p 百分位（p 传 0.95 = P95），「最近秩」法：排序后取第 ceil(p*n) 个。

    数据只有一两百条，这个方法足够准，无需线性插值。
    """
    if not values:
        return 0.0
    s = sorted(values)
    idx = math.ceil(p * len(s)) - 1   # 例：0.95 * 163 = 154.85 → ceil=155 → 第 156 个
    return s[max(0, idx)]


def chars_of_last(msgs: list[dict], n: int) -> int:
    """最后 n 条消息的 content 字符总数（近似 token 上界）。"""
    return sum(len(m.get('content', '')) for m in msgs[-n:])


def span_days(msgs: list[dict]) -> float:
    """这批消息里第一条到最后一条跨了多少天。"""
    if len(msgs) < 2:
        return 0.0
    return (msgs[-1]['ts'] - msgs[0]['ts']) / DAY_MS


def main() -> None:
    msgs, n_summary = load_messages()
    if not msgs:
        print('没读到聊天记录')
        return

    # ── 1. 概览 ──────────────────────────────────────────────
    days = sorted({day_of(m['ts']) for m in msgs})
    print('=== 数据概览 ===')
    print(f'真实聊天消息：{len(msgs)} 条（另 summary {n_summary} 条）')
    print(f'时间跨度：{days[0]} ~ {days[-1]}，共 {len(days)} 天')
    print()

    # ── 2. 每天消息条数 ───────────────────────────────────────
    per_day = Counter(day_of(m['ts']) for m in msgs)
    counts = list(per_day.values())
    print('=== 每天消息条数（按北京时间）===')
    print('  各天条数：', '  '.join(f'{d}:{per_day[d]}' for d in days))
    print(f'  均值 {statistics.mean(counts):.1f} · '
          f'中位数 {statistics.median(counts):.1f} · '
          f'P95 {percentile(counts, 0.95):.0f} · '
          f'最大 {max(counts)}')
    print()

    # ── 3. 每条消息字符数 ─────────────────────────────────────
    lens = [len(m.get('content', '')) for m in msgs]
    print('=== 每条消息字符数（中文 1 字 ≈ 0.6~1 token）===')
    print(f'  均值 {statistics.mean(lens):.0f} · '
          f'中位数 {statistics.median(lens):.0f} · '
          f'P95 {percentile(lens, 0.95):.0f} · '
          f'最大 {max(lens)}')
    print()

    # ── 4. 窗口大小 → 估算 token ──────────────────────────────
    # 这里用「1 字 = 1 token」做保守上界，实际中文通常更省
    print('=== 窗口大小 → 估算字符数（按 1 字=1 token 保守上界，64K 上限）===')
    for n in (20, 40, 60, 100, 200):
        c = chars_of_last(msgs, n)
        pct = c / CONTEXT_LIMIT * 100
        print(f'  窗口 {n:>3} 条 → 约 {c:>6} 字符，占 64K 的 {pct:.1f}%')
    print()

    # ── 5. 64K 窗口能放多少条 ─────────────────────────────────
    avg_len = statistics.mean(lens)
    p95_len = percentile(lens, 0.95)
    print('=== 64K 窗口能塞多少条（纯按字符数估算）===')
    print(f'  按平均长度（{avg_len:.0f} 字/条）：约 {CONTEXT_LIMIT / avg_len:.0f} 条')
    print(f'  按 P95 长度（{p95_len:.0f} 字/条）：约 {CONTEXT_LIMIT / p95_len:.0f} 条')
    print()

    # ── 6. 最近 N 条覆盖几天 ──────────────────────────────────
    print('=== 最近 N 条覆盖的天数（判断窗口够不够覆盖一整天）===')
    for n in (20, 40, 60, 100, 200):
        print(f'  最近 {n:>3} 条 → 覆盖 {span_days(msgs[-n:]):.1f} 天')


if __name__ == '__main__':
    main()
