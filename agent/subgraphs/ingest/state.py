"""灌库子图的状态、提案 schema 与结果结构（阶段 8.1 切片 1）。

数据流定位：
  - Proposal：模型输出的提案结构，propose_node 用它校验 LLM 的 JSON；
  - NodeResult：每个节点追加到 progress 里的一条时间线记录；
  - IngestState：LangGraph 图共享的 state 字段；
  - parse_proposal_json：把 LLM 原始字符串变成 Proposal 对象。

注: payload 是任务行的业务背包，progress 是背包里按节点顺序追加的时间线；
页面上看到的那条进度条，读的就是 payload.progress。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator


class Proposal(BaseModel):
    """模型输出的入库提案；Pydantic 负责校验字段类型、范围和重叠参数。"""
    # 字段细节切回切片 2 规格讨论时已拆过；第一遍只需知道：
    # propose_node 把 LLM 输出解析成 Proposal 再 model_dump() 存进 state["proposal"]
    # apply_node / commit_node 又会 Proposal.model_validate(...) 再校验一次

    # HITL#1
    # 给人判断“要不要入库”的字段
    title: str = Field(min_length=1, max_length=200)      # 提案标题：1~200 字符
    category: str = Field(min_length=1, max_length=100)     # 文档分类
    tags: list[str] = Field(default_factory=list, max_length=10)    # 标签列表，例 ["RAG", "检索"]
    summary: str = Field(default="", max_length=1000)       # 摘要，例 帮人快速判断要不要入库
    should_ingest: bool = True                              # 模型建议是否入库
    confidence: float = Field(ge=0.0, le=1.0)               # 模型自报置信度
    reason: str = Field(default="", max_length=1000)        # 解释模型为什么这样判断
    # 给程序执行切分的字段。apply 和 commit 真正使用它们
    chunk_strategy: Literal["markdown", "text"] = "markdown"    # 二选一：按标题切 / 纯文本递归切
    parent_size: int = Field(default=2048, ge=512, le=8192)     # 父块大小（字符数）
    parent_overlap: int = Field(default=128, ge=0, le=1024)     # 父块重叠
    child_size: int = Field(default=512, ge=128, le=2048)       # 子块大小
    child_overlap: int = Field(default=64, ge=0, le=512)        # 子块重叠

    # 所有字段类型检查完之后，再跑整体规划
    @model_validator(mode="after")
    def _check_overlap(self) -> "Proposal":
        """跨字段校验：重叠不能大于等于块大小。"""
        # 重叠大于等于块大小会让切分异常或死循环，所以拒绝
        if self.parent_overlap >= self.parent_size:
            raise ValueError("parent_overlap 必须小于 parent_size")
        # 子块同理
        if self.child_overlap >= self.child_size:
            raise ValueError("child_overlap 必须小于 child_size")
        return self

    @classmethod
    def get_schema_json(cls) -> str:
        """把 JSON Schema 注入 Prompt，让模型按字段输出。"""
        # model_json_schema() 根据上面的字段定义自动生成 schema；ensure_ascii=False 保留中文
        return json.dumps(cls.model_json_schema(), ensure_ascii=False)

    @classmethod
    def get_example_json(cls) -> str:
        """给模型一个完整示例，减少字段漏写。"""
        example = {
            "title": "RAG 架构学习笔记",
            "category": "技术笔记",
            "tags": ["RAG", "检索"],
            "summary": "介绍混合检索与父子分块。",
            "should_ingest": True,
            "confidence": 0.85,
            "reason": "内容完整，适合入库。",
            "chunk_strategy": "markdown",
            "parent_size": 2048,
            "parent_overlap": 128,
            "child_size": 512,
            "child_overlap": 64,
        }
        return json.dumps(example, ensure_ascii=False)

# progress 是 payload 里的“时间线列表”，其每个元素是一条如下的字典
@dataclass
class NodeResult:
    """单个节点的执行结果；按顺序累进 payload.progress 供页面/SSE 展示。"""

    node: str                   # 节点名， 如 "intake" / "analyze"
    ok: bool                    # 该节点是否成功
    message: str                # 页面显示的一句话，如 "解析完成： 1234字符 / 40行"
    latency_ms: int = 0         # 该节点耗时（毫秒）
    data: dict[str, Any] = field(default_factory=dict)  # 附加数据，如 {"char_count": 1234}

    def to_dict(self) -> dict[str, Any]:
        """转成普通 dict（JSONB 只能存 dict/列表，不能直接存 dataclass）。"""
        return asdict(self)     # dataclass -> dict，才能存 JSONB


class IngestState(TypedDict, total=False):
    """灌库子图的 State（切片 1：元数据 + 提案 + 切分摘要 + 结果）。

    Args:
        TypedDict 是给普通 dict 加“字段类型提示”
        total=False 表示字段都可缺省
    """

    # ── 输入/身份字段：prepare_upload 建任务时产生，run_ingest_graph 首次 invoke 放进 state ──
    task_id: str          # 任务主键，同时当 LangGraph 的 thread_id 和日志 job_id 来源
    job_id: str           # 日志上下文 id，bind_job_id 绑定到本线程
    filename: str         # 原始文件名，如 "笔记.md"
    object_key: str       # 最终入库路径 documents/YYYY/MM/文件名（prepare_upload 算好，commit 才写）
    staging_key: str      # 临时区路径 staging/<uuid>/<文件名>（上传时写这里，确认前后不动最终文件）
    file_md5: str         # 上传原始字节的 MD5，由 _compute_md5(file_data) 算出
    file_type: str        # 扩展名，如 ".md" / ".pdf"
    file_size: int        # 文件字节数

    # ── 各节点产物：由节点 return 合并进来，下一节点读取 ──
    analysis: dict[str, Any]    # analyze 产物：char_count/line_count/heading_count/preview...
    proposal: dict[str, Any]    # propose 产物：Proposal 校验后存成 dict
    staging: dict[str, Any]     # apply 产物：切分摘要（父块数/子块数/预览）

    # ── 人工确认结果：hitl_1/hitl_2 恢复后写 ──
    decision1: str        # 第一次人工确认结果："ok" 或 "discard"
    decision2: str        # 第二次人工确认结果："ok" 或 "discard"

    # ── 收尾结果与展示 ──
    commit_result: dict[str, Any]   # commit 产物：status/object_key/parent_count/child_count/bm25...
    verify_result: dict[str, Any]   # verify 产物：ok + checks 明细
    progress: list[dict[str, Any]]  # 按执行顺序累积的 NodeResult 字典，给页面/SSE 看
    error: str            # 错误信息字段（实际异常由 run_ingest_graph 写进任务行）


def parse_proposal_json(raw: str) -> Proposal:
    """解析 LLM 返回的提案 JSON：剥代码围栏、取首个 JSON 对象、Pydantic 校验。"""
    text = (raw or "").strip()          # None 当空串处理；先去首尾空白
    if text.startswith("```"):          # LLM 常把 JSON 包在 markdown 代码围栏里
        # 去掉所有 ``` 开头的行（不管有没有语言标记），再拼回去 strip
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()

    try:
        data = json.loads(text)         # 正常情况：整段就是 JSON
    except json.JSONDecodeError:        # 剥完还解析失败，就截第一个 { 到最后一个 }
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start: # 找不到成对花括号 → 模型没返回 JSON
            raise ValueError("模型输出中找不到 JSON 对象")
        data = json.loads(text[start : end + 1])

    if not isinstance(data, dict):      # 顶层必须是对象（不能是数组/字符串）
        raise ValueError("提案必须是 JSON 对象")
    # 最后一道：按 Proposal 字段类型/范围/自定义校验检查，不合格抛 ValidationError
    return Proposal.model_validate(data)
