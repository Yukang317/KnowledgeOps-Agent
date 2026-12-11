#!/usr/bin/env python3
"""自动日记 —— 每天 00:10 把前一天的聊天记录压成一篇 “工作记录”。

用法（在 /root/assistant/personal_assistant 下）：
    .venv/bin/python scripts/diary.py              # 写昨天
    .venv/bin/python scripts/diary.py 2026-12-09   # 补写某一天

数据来源：/root/assistant/feishu-bot/data/*.jsonl，每行一条消息
输出：docs/diary/<日期>.md

串联图：数据流：消息列表 → 原文字符串 → 日记正文 → 文件
main()
 ├─ load_day(day)              → 读昨天的消息
 │    └─ day_range(day)        → 先算出 [开始, 结束) 毫秒区间
 ├─ to_transcript(msgs)        → 拼成带时刻的对话原文
 ├─ call_model(day_str, transcript) → 调大模型写日记正文
 └─ mkdir + write_text         → 落盘成 md
"""

import json            # 读写 json（jsonl 每行就是一个 json）
import os              # 读环境变量（os.environ）
import sys             # 读命令行参数（sys.argv）
from datetime import date, datetime, time, timedelta   # 日期时间那套
from pathlib import Path        # 路径工具：能 .parent、能用 / 拼接
from zoneinfo import ZoneInfo   # 时区

from dotenv import load_dotenv  # 把 .env 读进环境变量
from openai import OpenAI       # 调 DeepSeek 的客户端

# ── 路径 ──────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent          # 文件所在目录.../scripts （绝对路径）
ROOT = HERE.parent                              # 上一级目录.../personal_assistant
CHAT_DATA = Path('/root/assistant/feishu-bot/data')     # 聊天记录的目录
OUT_DIR = ROOT / 'docs' / 'diary'               # 日记输出目录（/ 就是“拼接路径”）：/root/assistant/personal_assistant/docs/diary 

TZ = ZoneInfo('Asia/Shanghai')              # 时间戳按北京时间翻译，别信系统默认
MODEL = 'deepseek-chat'

load_dotenv(ROOT / '.env')                  # 把 .../personal_assistant/.env里的 key 读进环境变量

SYSTEM_PROMPT = """你叫大肥鱼，是他的哥们儿，也是替他记事的人。

现在你不是在回消息。你在写日记——记录 {day} 这一天你们聊了什么。
这篇写给你自己看，也给他以后翻回去看，所以只写真发生过的事。

怎么写：
1. 他没在聊天里提过的事，一个字都别补；不确定就略过，别猜、别替他圆。
2. 说人话。不要“值得一提的是”“综上所述”这种腔，不要抒情，不要结尾升华。
3. 用“他”指他，用“我”指你自己。
4. 人名、店名、时间、数字、待办，原样保留，别概括成“某个地方”“过几天”。
5. 输出 markdown，四个小节标题一个字都别改；某节今天真没内容就写“无”。


格式：

# {day}

## 今天
（按事情发生的先后，写你们聊了什么、定了什么。）

## 他的状态
（情绪、身体、作息、吃药、吃饭睡觉。只写记录里出现过的。）

## 挂着的事
- [ ] 他答应要做的
- [ ] 我该盯着提醒他的
- [ ] 没聊完的话头

## 几句原话
> 「……」——谁说的
"""



def day_range(day: date) -> tuple[int, int]:
    """某一天的 [开始, 结束)，单位毫秒。左闭右开，结束点归下一天
    算出某一天在时间轴上的 [开始, 结束) 区间。

    Args:
        day: 要算哪一天（只有年月日，没有时分秒）。

    Returns:
        (start_ms, end_ms) 二元组：
        start_ms = 这天 00:00 的毫秒时间戳；
        end_ms   = 第二天 00:00 的毫秒时间戳（左闭右开，结束点归下一天）。
    """
    start = datetime.combine(day, time(0, 0), tzinfo=TZ)                # 今天 00：00，time(0, 0) = 00:00:00
    #                       日期     时间       时区    
    end = datetime.combine(day + timedelta(days=1), time(0, 0), tzinfo=TZ)  # 明天 00：00
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)   # 秒->毫秒，取整



def load_day(day: date) -> list[dict]:
    """捞出这一天所有会话里的消息，按时间先后排好。

    Args:
        day: 要捞哪一天。

    Returns:
        list[dict]：每条消息一个 dict，至少含 ts（毫秒时间戳）、
        role（'user' 或 'assistant'）、content（文字）。
        assistant 的消息还可能带 message_id、as_reply。
        已按 ts 从小到大排序；这天没消息就返回 []。
    """
    start, end = day_range(day)         # 先算区间
    msgs = []
    # 遍历文件
    for f in sorted(CHAT_DATA.glob('*.jsonl')):     # ../feishu-bot/data目录下每个 .jsonl 文件
        with f.open(encoding='utf-8') as fh:        # 打开（with 自动关）
            # 遍历文件每一行
            for line in fh:                         # 一行一行读，几万行不吃内存
                line = line.strip()                 # 去掉行尾换行符
                if not line:                        # 空行跳过
                    continue
                m = json.loads(line)                # 一行 'json' -> dict
                if start <= m['ts'] < end:          # 落在区间内才收（左闭右开）
                    msgs.append(m)
    msgs.sort(key=lambda m:m['ts'])                 # 按时间戳排序
    return msgs
# msgs：
# [
#     # 每条消息 = 一个 dict（字典）
#     {'ts': 1796550207236, 'role': 'user', 'content': '你好'},

#     {'ts': 1796550207236, 'role': 'assistant', 'content': '嘿，来了。今天咋样？'},

#     {'ts': 1796834733432, 'role': 'assistant',
#      'content': '行吧 你这么说确实没毛病 都是给钱就能干的活',
#      'message_id': 'om_x100b7eac141e98a0b31c2c8a4ec16bb', 'as_reply': True},

#     {'ts': 1796834741957, 'role': 'user',
#      'content': '这周六吧',
#      'message_id': 'om_x100b7eac158334a4c372955281e7963'},
# ]


def to_transcript(msgs: list[dict]) -> str:
    """把消息列表拼成一段带时刻的对话原文，给模型当素材。

    Args:
        msgs: load_day() 返回的消息列表。

    Returns:
        str：多行文本，每行形如 "[HH:MM] 他/我：内容"，
        行与行之间用换行符 \n 连接。
    """
    lines = []
    for m in msgs:
        t = datetime.fromtimestamp(m['ts'] / 1000, TZ).strftime('%H:%M')    # 毫秒->秒->几点几分
        who = '他' if m['role'] == 'user' else '我'         # user 说=他，assistant 说=我
        lines.append(f'[{t}] {who}：{m["content"]}')         # 示例：[14:23] 他：面试咋样
    return '\n'.join(lines)                         # 各行用换行连起来
# 返回值示例：
# [14:23] 他：面试咋样
# [14:25] 我：感觉没答好
# [14:26] 他：就一道题卡住了


def call_model(day_str: str, transcript: str) -> str:
    """把消息列表拼成一段带时刻的对话原文，给模型当素材。

    Args:
        msgs: load_day() 返回的消息列表。

    Returns:
        str：多行文本，每行形如 "[HH:MM] 他/我：内容"，
        行与行之间用换行符 \n 连接。
    """
    key = os.environ.get('DEEPSEEK_API_KEY')    # 从环境变量拿 key
    if not key:
        raise SystemExit('没读到 DEEPSEEK_API_KEY，检查 .env')
    base = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')

    client = OpenAI(api_key=key, base_url=base) # 建客户端
    resp = client.chat.completions.create(      # 发一次对话请求
        model=MODEL,
        messages=[
            {
                'role': 'system', 'content': SYSTEM_PROMPT.replace('{day}', day_str)    # {day} 换成日期
            },
            {
                'role': 'user', 'content': f'## {day_str} 的聊天记录\n\n{transcript}'
            },
        ],
        temperature=0.4,            # 记录要稳，别让模型自由发挥
    )   
    return resp.choices[0].message.content.strip()     # 去正文，去首尾空白



def main() -> int:
    """程序入口：读昨天（或指定某天）的消息 → 写日记 → 落盘成 md。

    Returns:
        int：0 表示正常结束（含"这天没消息"）。
    """
    if len(sys.argv) > 1:                       # python scripts/diary.py 2026-12-09 ，是否有后者这个日期参数
        day = date.fromisoformat(sys.argv[1])   # '2026-12-09' -> 日期
    else:
        day = (datetime.now(TZ) - timedelta(days=1)).date()     # 没传：现在 - 1天 = 昨天，.date() 只留日期

    day_str = day.isoformat()                   # 日期 -> '2026-12-09'
    msgs = load_day(day)
    if not msgs:
        print(f'{day_str} 没有聊天记录，跳过')
        return 0

    transcript = to_transcript(msgs)
    print(f'{day_str} 共 {len(msgs)} 条消息 / {len(transcript)} 字，开始写……')

    text = call_model(day_str, transcript)          # 让模型写日记

    OUT_DIR.mkdir(parents=True, exist_ok=True)      # 建目录（没有才建，有了不报错）
    out = OUT_DIR / f'{day_str}.md'                 # 拼出输出文件路径: /root/assistant/personal_assistant/docs/diary/2026-12-09.md
    out.write_text(text + f'\n\n<!-- 原始消息 {len(msgs)} 条 -->\n', encoding='utf-8')
    print(f'写好: {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())


