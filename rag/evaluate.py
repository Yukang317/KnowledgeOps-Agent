"""
rag/evaluate.py — RAG 评估模块

基于 RAGAS 框架的轻量编排层：从 Milvus 自动采样文档、生成测试集、
调用 RagService 获取回答、计算 4 个评估指标、保存 JSON 报告。

工作流程（5 步管线）：
  ① Milvus child_chunks 随机采样 → parent_id 回溯父块 → LangChain Document
  ② RAGAS TestsetGenerator 自动出题（LLM-as-judge，5 条）
  ③ 依次调 RagService.query() 获取系统回答
  ④ RAGAS evaluate() 计算：faithfulness / context_recall / context_precision / answer_relevancy
  ⑤ 保存 eval_results/ 下 JSON 报告 + 打印控制台摘要

使用方式：
  cd personal_assistant && .venv/bin/python -m rag.evaluate

参考：
  - MilDoc ragas_evaluator.py（RAGAS 集成模式）
  - RAGAS 0.4.x 文档（TestsetGenerator + evaluate API）
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import Dataset

# RAGAS（0.4.x API）
from ragas import evaluate as ragas_evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.testset import Testset, TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)

# LangChain（用于 RAGAS 的 LLM / Embedding / Document）
from langchain_core.documents import Document as LangchainDocument
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 项目内
from rag.config import Config
from rag.embedding import EmbeddingService
from rag.rag_service import RagService
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.rrf_fusion import RRFFusion
from rag.retrieval.vector_retriever import VectorRetriever
from rag.storage.vector_store import MilvusVectorStore

logger = logging.getLogger(__name__)

# 输出目录（评估结果保存位置）
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "eval_results"

# 默认测试集大小
DEFAULT_TEST_SIZE = 5

# 中文输出字段映射（保留 RAGAS 英文 metric 名便于对照）
METRIC_LABELS: Dict[str, str] = {
    "faithfulness": "忠实度 (faithfulness)",
    "context_recall": "上下文召回率 (context_recall)",
    "context_precision": "上下文精确率 (context_precision)",
    "answer_relevancy": "答案相关性 (answer_relevancy)",
}

SYNTHESIZER_LABELS: Dict[str, str] = {
    "single_hop_specific_query_synthesizer": "单跳查询 (single_hop)",
    "multi_hop_specific_query_synthesizer": "多跳查询 (multi_hop)",
    "multi_hop_abstract_query_synthesizer": "多跳抽象查询 (multi_hop_abstract)",
}

QUERY_STYLE_LABELS: Dict[str, str] = {
    "POOR_GRAMMAR": "语法较差 (POOR_GRAMMAR)",
    "MISSPELLED": "含拼写错误 (MISSPELLED)",
    "PERFECT_GRAMMAR": "语法规范 (PERFECT_GRAMMAR)",
}

QUERY_LENGTH_LABELS: Dict[str, str] = {
    "SHORT": "短 (SHORT)",
    "MEDIUM": "中 (MEDIUM)",
    "LONG": "长 (LONG)",
}


def _sanitize_json_value(obj: Any) -> Any:
    """清理 NaN/Inf，保证 JSON 可序列化。"""
    import math

    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _label_synthesizer(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    return SYNTHESIZER_LABELS.get(name, name)


def _label_query_style(style: Optional[str]) -> Optional[str]:
    if not style:
        return None
    return QUERY_STYLE_LABELS.get(style, style)


def _label_query_length(length: Optional[str]) -> Optional[str]:
    if not length:
        return None
    return QUERY_LENGTH_LABELS.get(length, length)


def _decode_synthesizer(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    for key, zh in SYNTHESIZER_LABELS.items():
        if label == zh or label == key:
            return key
    return label


def _decode_query_style(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    for key, zh in QUERY_STYLE_LABELS.items():
        if label == zh or label == key:
            return key
    return label


def _decode_query_length(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    for key, zh in QUERY_LENGTH_LABELS.items():
        if label == zh or label == key:
            return key
    return label


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json_value(data), f, ensure_ascii=False, indent=2)


def _testset_to_zh_records(testset: Testset) -> List[Dict[str, Any]]:
    """RAGAS Testset → 中文 JSON 记录列表。"""
    records: List[Dict[str, Any]] = []
    for row in testset.to_list():
        records.append({
            "问题": row.get("user_input", ""),
            "参考答案": row.get("reference", ""),
            "参考上下文": row.get("reference_contexts") or [],
            "虚拟用户": row.get("persona_name"),
            "问题风格": _label_query_style(row.get("query_style")),
            "问题长度": _label_query_length(row.get("query_length")),
            "出题器": _label_synthesizer(row.get("synthesizer_name")),
        })
    return records


def _zh_record_to_ragas(row: Dict[str, Any]) -> Dict[str, Any]:
    """中文 JSON 记录 → RAGAS from_list 格式（兼容旧英文键）。"""
    import math

    def _norm_optional(val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, float) and math.isnan(val):
            return None
        return val

    if "问题" in row or "user_input" in row:
        question = row.get("问题", row.get("user_input", ""))
        reference = row.get("参考答案", row.get("reference", ""))
        contexts = row.get("参考上下文", row.get("reference_contexts", []))
        synthesizer_raw = _norm_optional(row.get("出题器", row.get("synthesizer_name")))
        style_raw = _norm_optional(row.get("问题风格", row.get("query_style")))
        length_raw = _norm_optional(row.get("问题长度", row.get("query_length")))
        persona = _norm_optional(row.get("虚拟用户", row.get("persona_name")))
        item = {
            "user_input": question,
            "reference": reference,
            "reference_contexts": contexts or [],
            "synthesizer_name": _decode_synthesizer(synthesizer_raw),
        }
        if persona is not None:
            item["persona_name"] = persona
        if style_raw is not None:
            item["query_style"] = _decode_query_style(style_raw)
        if length_raw is not None:
            item["query_length"] = _decode_query_length(length_raw)
        return item
    # 已是 RAGAS 键
    cleaned = {k: _norm_optional(v) for k, v in row.items()}
    if cleaned.get("persona_name") is None:
        cleaned.pop("persona_name", None)
    if cleaned.get("query_style") is None:
        cleaned.pop("query_style", None)
    if cleaned.get("query_length") is None:
        cleaned.pop("query_length", None)
    return cleaned


def _sample_scores_to_zh(row: Dict[str, Any]) -> Dict[str, Any]:
    """单条评估样本 → 中文字段名。"""
    zh_row = {
        "问题": row.get("user_input", row.get("question", "")),
        "检索上下文": row.get("retrieved_contexts", row.get("contexts", [])),
        "系统回答": row.get("response", row.get("answer", "")),
        "参考答案": row.get("reference", row.get("ground_truth", "")),
    }
    for metric_key, label in METRIC_LABELS.items():
        if metric_key in row:
            zh_row[label] = row[metric_key]
    return zh_row


def _metric_means_to_zh(means: Dict[str, Any]) -> Dict[str, Any]:
    return {
        METRIC_LABELS[key]: means[key]
        for key in METRIC_LABELS
        if key in means
    }


# ═══════════════════════════════════════════════════════════════════════
# 1. RAGAS 组件初始化
# ═══════════════════════════════════════════════════════════════════════

def _build_ragas_metrics() -> list:
    """构建 RAGAS 指标列表（DeepSeek 仅支持 n=1，answer_relevancy 需降 strictness）。"""
    return [
        faithfulness,
        context_recall,
        context_precision,
        AnswerRelevancy(strictness=1),
    ]


def _build_ragas_llm_wrapper(temperature: float = 0.0) -> LangchainLLMWrapper:
    """创建 RAGAS 使用的 LLM 包装器（bypass_n 避免 DeepSeek 拒绝 n>1）。"""
    return LangchainLLMWrapper(
        _build_ragas_llm(temperature=temperature),
        bypass_n=True,
    )


def _build_ragas_llm(temperature: float = 0.0) -> ChatOpenAI:
    """创建 RAGAS 使用的 LLM 客户端（DeepSeek，OpenAI 兼容接口）。

    Args:
        temperature: 出题/打分的温度（0.0 = 确定性输出，保证可复现）

    Returns:
        配置好的 ChatOpenAI 实例
    """
    return ChatOpenAI(
        api_key=Config.LLM_API_KEY,
        base_url=Config.LLM_BASE_URL,
        model=Config.LLM_MODEL,
        temperature=temperature,
    )


def _build_ragas_embeddings() -> HuggingFaceEmbeddings | OpenAIEmbeddings:
    """创建 RAGAS 使用的 Embedding 客户端。

    与主 RAG 链路一致：ECS 默认 ``EMBEDDING_MODE=api`` 走 SiliconFlow；
    本地模式才加载 BGE。

    Returns:
        配置好的 Embedding 实例
    """
    if Config.EMBEDDING_MODE == "api":
        return OpenAIEmbeddings(
            api_key=Config.EMBEDDING_API_KEY,
            base_url=Config.EMBEDDING_API_BASE,
            model=Config.EMBEDDING_API_MODEL,
        )
    return HuggingFaceEmbeddings(
        model_name=Config.EMBEDDING_LOCAL_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},   # L2 归一化，和Milvus IP 度量一致
    )

# ═══════════════════════════════════════════════════════════════════════
# 2. 文档加载（Milvus 采样 + 父块回溯）
# ═══════════════════════════════════════════════════════════════════════

def _load_parent_docs_from_milvus(
    n: int = DEFAULT_TEST_SIZE,
    embedding_dim: int = 1024,
) -> List[LangchainDocument]:
    """从 Milvus child_chunks 随机采样，通过 parent_id 回溯父块，返回 LangChain Document 列表。

    原理：
      随机向量（np.random.randn）与库内任意实际向量都不相似，
      在 child_chunks 中做 ANN 搜索 → 得到随机采样效果。
      从返回结果的 metadata 中提取 parent_id，再查 parent_chunks 拿到完整父块文本。

    Args:
        n: 采样数量
        embedding_dim: 向量维度（默认 1024，对应 BGE-large）

    Returns:
        LangChain Document 列表，每个 Document 的 page_content 为父块全文，
        metadata 包含 doc_name / doc_type / parent_id 等字段
    """
    # TODO(human): ① 创建 MilvusVectorStore → ② 生成随机向量 → ③ 在 child_chunks 搜索
    #              ④ 去重 parent_id → ⑤ 查 parent_chunks 拿完整文本 → ⑥ 包成 LangChain Document
    # ① 创建向量存储实例
    vs = MilvusVectorStore()

    # ② 生成随机向量（标准正态分布，与库内任意向量都不相似）
    random_vec = np.random.randn(embedding_dim).tolist()

    # ③ 搜索 child_chunks——search() 内部会自动回溯父块
    results = vs.search(query_vector=random_vec, top_k=n)

    # ④ 去重 parent_id + 包成 LangChain Document
    documents = []
    seen = set()
    for r in results:
        pid = r.get("parent_id", "")
        if pid in seen:
            continue
        seen.add(pid)
        documents.append(LangchainDocument(
            page_content=r.get("parent_content", r.get("child_content", "")),
            metadata={
                "doc_name": r.get("doc_name", "未知"),
                "doc_type": r.get("doc_type", ""),
                "parent_id": pid,
            },
        ))
    return documents


# ═══════════════════════════════════════════════════════════════════════
# 3. 测试集生成
# ═══════════════════════════════════════════════════════════════════════

def _load_cached_testset(path: Path, min_size: int = 1) -> Optional[Testset]:
    """从 JSON 缓存加载测试集（支持中文/英文两种键名）。"""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # 新版报告内嵌测试集
        data = data.get("测试集") or data.get("testset") or []
    if len(data) < min_size:
        return None
    ragas_rows = [_zh_record_to_ragas(row) for row in data]
    return Testset.from_list(ragas_rows)


def _extract_test_items(testset: Testset) -> tuple[list[str], list[str]]:
    """从 RAGAS Testset 提取问题与参考答案。"""
    questions: list[str] = []
    ground_truths: list[str] = []
    for sample in testset.samples:
        ev = sample.eval_sample
        questions.append(ev.user_input or "")
        ground_truths.append(ev.reference or "")
    return questions, ground_truths


def generate_testset(
    documents: List[LangchainDocument],
    test_size: int = DEFAULT_TEST_SIZE,
    output_dir: Optional[Path] = None,
) -> Testset:
    """用 RAGAS TestsetGenerator 从文档自动生成 {问题, 标准答案, 上下文} 三元组。

    Args:
        documents: LangChain Document 列表（来自 _load_parent_docs_from_milvus）
        test_size: 生成测试样本数量
        output_dir: 保存目录（None 则默认 OUTPUT_DIR）

    Returns:
        RagasDataset，包含 question / ground_truth / contexts 列
    """
    # TODO(human): ① 调 _build_ragas_llm + _build_ragas_embeddings
    #              ② TestsetGenerator.from_langchain(llm, embeddings)
    #              ③ generator.generate_with_langchain_docs(docs, testset_size, query_distribution)
    #              ④ 保存 JSON（可选，方便后续不重复生成）
    # ① 初始化 RAGAS 组件
    llm = _build_ragas_llm(temperature=0.0)
    embeddings = _build_ragas_embeddings()

    # ② 创建 TestsetGenerator（RAGAS 0.4.x API）
    generator = TestsetGenerator.from_langchain(
        llm=llm,
        embedding_model=embeddings,       # 注意参数名是 embedding_model
    )

    # 只用 single-hop 出题，避免 multi-hop 偶发 JSON 解析失败
    single_hop = SingleHopSpecificQuerySynthesizer(llm=generator.llm)

    # ③ 自动生成测试集（Milvus 父块已是预切分 chunk，走 prechunked 路径，避免 headlines 报错）
    print(f"正在从 {len(documents)} 个文档块生成 {test_size} 条测试样本...")
    testset = generator.generate_with_chunks(
        chunks=documents,
        testset_size=test_size,
        query_distribution=[(single_hop, 1.0)],
    )
    print(f"测试集生成完成，共 {len(testset)} 条")

    # ④ 保存中文 JSON 备份
    out_dir = output_dir or OUTPUT_DIR
    save_path = out_dir / "testset.json"
    _write_json(save_path, _testset_to_zh_records(testset))
    print(f"测试集已保存: {save_path}")

    return testset



# ═══════════════════════════════════════════════════════════════════════
# 4. RagService 初始化
# ═══════════════════════════════════════════════════════════════════════

def _init_rag_service() -> RagService:
    """初始化 RagService，注入全部依赖（Embedding → Milvus → BM25 → VectorRetriever → RRF）。

    构造顺序遵循 rag_service.py 头部示例代码的结构。

    Returns:
        完全初始化的 RagService 实例
    """
    # 1. 创建向量存储实例，内部连接到 Milvus
    vs = MilvusVectorStore()

    # 2. 从 Milvus 查询所有 child_chunks，用于构建 BM25
    embedding_model = Config.get_embedding_model_name()
    all_chunks = vs.client.query(
        collection_name=Config.MILVUS_CHILD_COLLECTION,
        filter=f'embedding_model == "{embedding_model}"',
        output_fields=["child_id", "content", "doc_name"],
        limit=2000,         # 足够大，保证覆盖当前文档量
    )

    # 3. 构建 BM25 索引（全量语料库）
    bm25 = BM25Index(language="zh")
    texts = [c["content"] for c in all_chunks]
    ids = [c["child_id"] for c in all_chunks]
    bm25.build_index(texts, ids)

    # 4. 创建向量检索器 + 融合器
    emb = EmbeddingService()    #   最后创建（加载 BGE 模型，占用内存
    retriever = VectorRetriever(emb, vs)
    rrf = RRFFusion(k=60)

    # 5. 组装 RagService
    return RagService(
        bm25_index=bm25,
        vector_retriever=retriever,
        rrf_fusion=rrf,
    )



# ═══════════════════════════════════════════════════════════════════════
# 5. 评估主流程
# ═══════════════════════════════════════════════════════════════════════

def evaluate_rag(rag_service: RagService, testset: Testset) -> Dict[str, Any]:
    """使用 RAGAS 评估 RagService 性能。

    对 testset 中每个问题：
      1. 调用 rag_service.query(question) 获取系统回答
      2. 收集 answer（回答文本）和 contexts（检索到的文档内容）
    然后构建评估数据集，调用 ragas.evaluate() 计算 4 个指标。

    Args:
        rag_service: 已初始化的 RagService
        testset: RAGAS 生成的测试集（含 question / ground_truth 列）

    Returns:
        评估结果字典，包含各指标均值和每条样本的明细
    """
    print("开始评估 RagService 性能...")
    test_questions, test_ground_truths = _extract_test_items(testset)
    print(f"正在评估 {len(test_questions)} 个测试样本...")
    
    questions = []
    answers = []
    contexts_list = []
    ground_truths = []

    for i, question in enumerate(test_questions, 1):
        print(f" - [{i}/{len(test_questions)}] 查询：{question[:60]}...")
        result = rag_service.query(question)

        # 提取回答和检索到的文档文本
        answer = result.get("answer", "")
        sources = result.get("sources", [])
        # 优先用 parent_text（传给 LLM 的完整上下文）
        ctx = [s.get("parent_text") or s.get("text", "") for s in sources]

        questions.append(question)
        answers.append(answer)
        contexts_list.append(ctx)
        ground_truths.append(test_ground_truths[i - 1])

    # 构建 RAGAS 评估数据集
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    # 调 RAGAS 自动打分
    print("正在调用 RAGAS 自动打分...")
    llm = _build_ragas_llm_wrapper(temperature=0.0)
    embeddings = _build_ragas_embeddings()
    scores = ragas_evaluate(
        dataset=eval_dataset,
        metrics=_build_ragas_metrics(),
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    # 处理 NaN/Inf → None（JSON 序列化兼容）。not a number / 无穷大，python中的float类型中存在，但JSON不支持
    result = scores.to_pandas().to_dict(orient="records")
    import math

    # 清理函数，把 NaN 和 inf 转成 None（JSON 可以序列化 null）
    def sanitize(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    # cleaned = {k: sanitize(v) for k, v in result.items() if k !="question"} # 回滚
    # 更好的方式：对每行逐值清理。每一行是每个样本的评估结果，再对每一行的每个字段调用sanitize()
    cleaned_rows = []
    for row in result:
        cleaned_rows.append({k: sanitize(v) for k, v in row.items()})
    
    # 计算各指标均值（只统计数值型字段，跳过 question 等文本列）
    means = {}
    metric_keys = ("faithfulness", "context_recall", "context_precision", "answer_relevancy")
    for key in metric_keys:
        vals = [
            r[key] for r in cleaned_rows
            if key in r and isinstance(r[key], (int, float)) and r[key] is not None
        ]
        means[key] = sum(vals) / len(vals) if vals else None
    # 最终结果示例：
    # means = {
    #     "faithfulness": 0.875,
    #     "context_recall": 0.917,
    #     "context_precision": 0.80,
    #     "answer_relevancy": 0.877
    # }

    return {
        "metric_means": means,
        "per_sample": cleaned_rows,
    }



# ═══════════════════════════════════════════════════════════════════════
# 6. 结果输出
# ═══════════════════════════════════════════════════════════════════════

def save_report(
    scores: Dict[str, Any],
    testset: Testset,
    output_dir: Optional[Path] = None,
) -> Path:
    """将评估结果和测试集保存为带时间戳的 JSON 文件。

    Args:
        scores: evaluate_rag 返回的评估分数
        testset: 测试集（转为 DataFrame 保存，方便人工复查）
        output_dir: 输出目录（None 则默认 OUTPUT_DIR）

    Returns:
        生成的 JSON 文件路径
    """
    # TODO(human): ① output_dir.mkdir(parents=True, exist_ok=True)
    #              ② 构建 report dict（时间戳 / 指标 / 测试样本明细）
    #              ③ json.dump 写入 {output_dir}/eval_report_{timestamp}.json
    # 确定输出目录
    out_dir = output_dir or OUTPUT_DIR
    # 如果父目录不存在则自动创建，目录已存在也不报错
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = out_dir / f"eval_report_{timestamp}.json"

    report = {
        "评估时间": timestamp,
        "说明": "RAGAS 自动评估报告（字段中文展示，括号内为 RAGAS 英文 metric 名）",
        "样本数量": len(scores.get("per_sample", [])),
        "指标均分": _metric_means_to_zh(scores.get("metric_means", {})),
        "样本明细": [_sample_scores_to_zh(row) for row in scores.get("per_sample", [])],
        "测试集": _testset_to_zh_records(testset),
    }

    _write_json(report_path, report)

    print(f"评估报告已保存: {report_path}")
    return report_path


def print_summary(scores: Dict[str, Any]) -> None:
    """在控制台打印评估结果摘要（Markdown 格式）。"""
    # TODO(human): 逐项打印 faithfulness / context_recall / context_precision / answer_relevancy 的均值
    means = scores.get("metric_means", {})
    print("\n" + "=" * 50)
    print("          RAG 评估结果")
    print("=" * 50)
    labels = {
        #    key                            label
        "faithfulness":         "忠实度         (faithfulness)",
        "context_recall":       "上下文召回率   (context_recall)",
        "context_precision":    "上下文精确率   (context_precision)",
        "answer_relevancy":     "答案相关性     (answer_relevancy)",
    }

    for key, label in labels.items():
        # 每个指标的均值数值
        val = means.get(key)
        if val is not None:
            # 保留三位小数。结果示例：忠实度         (faithfulness): 0.875
            print(f" {label}: {val:.3f}")
        else:
            print(f" {label}: N/A")
    print("=" * 50)


# ═══════════════════════════════════════════════════════════════════════
# 7. CLI 入口
# ═══════════════════════════════════════════════════════════════════════

def main(test_size: int = DEFAULT_TEST_SIZE):
    """评估主入口：串联 5 步管线。

    Args:
        test_size: 测试样本数（默认 5）
    """
    # TODO(human): ① print 开始横幅
    #              ② docs = _load_parent_docs_from_milvus(n=test_size)
    #              ③ testset = generate_testset(docs, test_size)
    #              ④ rag_service = _init_rag_service()
    #              ⑤ scores = evaluate_rag(rag_service, testset)
    #              ⑥ save_report(scores, testset)
    #              ⑦ print_summary(scores)
    print("╔══════════════════════════════════════════╗")
    print("║     RAG 评估管线 — RAGAS 自动评估       ║")
    print("╚══════════════════════════════════════════╝")
    print(f"  测试样本数: {test_size}")

    try:
        # Step 1: 从 Milvus 随机采样父块
        print("\n── ① 文档采样 ──")
        docs = _load_parent_docs_from_milvus(n=test_size)
        if len(docs) < test_size:
            print(f"警告：实际加载的文档数少于测试样本数{test_size}，仅加载了 {len(docs)} 个文档")
        print(f"   采样完成: {len(docs)} 个文档块")

        # Step 2: RAGAS 自动出题（优先复用缓存，避免重复 LLM 调用）
        print("\n── ② 自动出题 ──")
        cache_path = OUTPUT_DIR / "testset.json"
        testset = _load_cached_testset(cache_path, min_size=1)
        if testset is not None:
            print(f"   复用缓存测试集: {cache_path} ({len(testset)} 条)")
        else:
            testset = generate_testset(docs, test_size=len(docs))

        # Step 3: 初始化 RagService（BM25 + Vector + RRF）
        print("\n── ③ 初始化 RagService ──")
        rag_service = _init_rag_service()
        print("   RagService 就绪")

        # Step 4: 评估
        print("\n── ④ 评估 ──")
        scores = evaluate_rag(rag_service, testset)

        # Step 5: 保存 + 打印
        print("\n── ⑤ 结果 ──")
        save_report(scores, testset)
        print_summary(scores)

    except Exception as e:
        print(f"\n❌ 评估管线执行失败: {e}")
        import traceback
        traceback.print_exc() # 打印完整错误堆栈信息的函数。


if __name__ == "__main__":
    main()
