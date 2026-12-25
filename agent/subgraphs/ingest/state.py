"""灌库子图的状态、提案 schema 与结果结构（阶段 8.1 切片 1）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator


class Proposal(BaseModel):
    """模型输出的入库提案；Pydantic 负责校验字段类型、范围和重叠参数。"""

    title: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1, max_length=100)
    tags: list[str] = Field(default_factory=list, max_length=10)
    summary: str = Field(default="", max_length=1000)
    should_ingest: bool = True
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=1000)
    chunk_strategy: Literal["markdown", "text"] = "markdown"
    parent_size: int = Field(default=2048, ge=512, le=8192)
    parent_overlap: int = Field(default=128, ge=0, le=1024)
    child_size: int = Field(default=512, ge=128, le=2048)
    child_overlap: int = Field(default=64, ge=0, le=512)

    @model_validator(mode="after")
    def _check_overlap(self) -> "Proposal":
        if self.parent_overlap >= self.parent_size:
            raise ValueError("parent_overlap 必须小于 parent_size")
        if self.child_overlap >= self.child_size:
            raise ValueError("child_overlap 必须小于 child_size")
        return self

    @classmethod
    def get_schema_json(cls) -> str:
        """把 JSON Schema 注入 Prompt，让模型按字段输出。"""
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


@dataclass
class NodeResult:
    """单个节点的执行结果；按顺序累进 payload.progress 供页面/SSE 展示。"""

    node: str
    ok: bool
    message: str
    latency_ms: int = 0
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IngestState(TypedDict, total=False):
    """灌库子图的 State（切片 1：元数据 + 提案 + 切分摘要 + 结果）。"""

    task_id: str
    job_id: str
    filename: str
    object_key: str
    staging_key: str
    file_md5: str
    file_type: str
    file_size: int
    analysis: dict[str, Any]
    proposal: dict[str, Any]
    staging: dict[str, Any]
    decision1: str
    decision2: str
    commit_result: dict[str, Any]
    verify_result: dict[str, Any]
    progress: list[dict[str, Any]]
    error: str


def parse_proposal_json(raw: str) -> Proposal:
    """解析 LLM 返回的提案 JSON：剥代码围栏、取首个 JSON 对象、Pydantic 校验。"""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("```")
        ).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("模型输出中找不到 JSON 对象")
        data = json.loads(text[start : end + 1])

    if not isinstance(data, dict):
        raise ValueError("提案必须是 JSON 对象")
    return Proposal.model_validate(data)
