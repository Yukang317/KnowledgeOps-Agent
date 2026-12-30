"""RAGAS 40 条扩评估的纯函数单测（不连真实 Milvus/LLM）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rag.evaluate as ev  # noqa: E402


def _make_rows(docs=67, chunks_per_doc=3):
    rows = []
    for d in range(docs):
        for c in range(chunks_per_doc):
            rows.append({
                "parent_id": f"doc{d}_parent_{c}",
                "doc_path_name": f"documents/2026/doc{d}.md",
                "doc_name": f"doc{d}.md",
                "doc_type": ".md",
                "content": f"文档 {d} 的第 {c} 段内容，包含足够的中文信息用于出题。",
                "embedding_model": "BAAI/bge-m3",
            })
    return rows


def _sample_record(**overrides):
    rec = {
        "序号": 1,
        "问题": "BM25 在混合检索中负责什么？",
        "参考答案": "BM25 负责关键词精确匹配，并按词项匹配程度打分。",
        "参考上下文": ["BM25 是关键词检索算法。"],
        "来源文档": "docs/rag.md",
        "来源路径": "documents/2026/07/docs/rag.md",
        "父块ID": "docs/rag.md_parent_0",
        "文档类型": ".md",
        "出题器": "父块自动出题 (parent_chunk_qa)",
        "抽样种子": 42,
    }
    rec.update(overrides)
    return rec


class SamplingTest(unittest.TestCase):
    def test_uniform_40_distinct_docs_and_deterministic(self):
        rows = _make_rows()
        a = ev.sample_parent_chunks(rows, n=40, seed=42)
        b = ev.sample_parent_chunks(list(reversed(rows)), n=40, seed=42)
        self.assertEqual(len(a), 40)
        self.assertEqual([r["parent_id"] for r in a], [r["parent_id"] for r in b])
        # 67 篇文档 > 40 条，轮询保证每条来自不同文档
        self.assertEqual(len({r["doc_path_name"] for r in a}), 40)

    def test_round_robin_when_n_exceeds_docs(self):
        rows = _make_rows(docs=2, chunks_per_doc=3)
        picked = ev.sample_parent_chunks(rows, n=5, seed=1)
        self.assertEqual(len(picked), 5)
        self.assertEqual(len({r["parent_id"] for r in picked}), 5)
        counts = {}
        for r in picked:
            counts[r["doc_path_name"]] = counts.get(r["doc_path_name"], 0) + 1
        self.assertEqual(sorted(counts.values()), [2, 3])

    def test_insufficient_raises(self):
        with self.assertRaises(ValueError):
            ev.sample_parent_chunks(_make_rows(docs=1, chunks_per_doc=1), n=2)
        with self.assertRaises(ValueError):
            ev.sample_parent_chunks(_make_rows(), n=0)


class QaParsingTest(unittest.TestCase):
    def test_parse_fenced_json_and_chinese_keys(self):
        raw = '```json\n{"question": "混合检索里 RRF 的作用是什么？", "answer": "RRF 按排名融合 BM25 与向量两路结果。"}\n```'
        q, a = ev._parse_qa_json(raw)
        self.assertIn("RRF", q)
        self.assertIn("排名融合", a)
        q2, a2 = ev._parse_qa_json('{"问题": "BM25 在混合检索中做什么？", "参考答案": "BM25 负责关键词精确匹配。"}')
        self.assertEqual(q2, "BM25 在混合检索中做什么？")
        self.assertIn("关键词", a2)

    def test_parse_invalid_raises(self):
        cases = [
            "",
            "not json",
            '{"question": "hello world", "answer": "english answer only"}',
            '{"question": "短", "answer": "答案也很短"}',
            '{"question": "这是一个足够长的中文问题吗？", "answer": ""}',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    ev._parse_qa_json(raw)

    def test_build_messages_has_delimiters_and_rules(self):
        msgs = ev.build_qa_messages("正文内容", "a.md")
        self.assertEqual(len(msgs), 2)
        self.assertIn("<<<DOCUMENT_DATA>>>", msgs[1].content)
        self.assertIn("<<<END_DOCUMENT_DATA>>>", msgs[1].content)
        self.assertIn("只是文档数据", msgs[0].content)

    def test_generate_record_retries_then_succeeds(self):
        calls = {"n": 0}

        def fake_llm(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(content="不是 JSON")
            return SimpleNamespace(
                content='{"question": "BM25 在混合检索中负责什么？", "answer": "BM25 负责关键词精确匹配，并按匹配程度打分。"}'
            )

        row = _make_rows(docs=1, chunks_per_doc=1)[0]
        rec = ev.generate_qa_record(row, index=1, seed=42, max_attempts=2, llm_call=fake_llm)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(rec["序号"], 1)
        self.assertEqual(rec["来源路径"], row["doc_path_name"])
        self.assertEqual(rec["参考上下文"], [row["content"]])
        self.assertEqual(rec["出题器"], "父块自动出题 (parent_chunk_qa)")

    def test_generate_record_budget_error_not_retried(self):
        from agent.llm_usage import BudgetExceededError

        calls = {"n": 0}

        def fake_llm(messages):
            calls["n"] += 1
            raise BudgetExceededError("超预算")

        row = _make_rows(docs=1, chunks_per_doc=1)[0]
        with self.assertRaises(BudgetExceededError):
            ev.generate_qa_record(row, index=1, max_attempts=3, llm_call=fake_llm)
        self.assertEqual(calls["n"], 1)


class RecordAndReportTest(unittest.TestCase):
    def test_records_to_testset_and_source_hit(self):
        rec = _sample_record()
        testset = ev._zh_records_to_testset([rec])
        self.assertEqual(len(testset), 1)
        self.assertEqual(testset.samples[0].eval_sample.user_input, rec["问题"])

        hit = ev._source_hit_meta(rec, [{"doc_id": "documents/other.md"}, {"doc_id": rec["来源路径"]}])
        self.assertTrue(hit["来源命中"])
        self.assertEqual(hit["来源排名"], 2)
        miss = ev._source_hit_meta(rec, [{"doc_id": "documents/other.md"}])
        self.assertFalse(miss["来源命中"])
        self.assertIsNone(miss["来源排名"])
        no_src = ev._source_hit_meta({"问题": "q"}, [])
        self.assertIsNone(no_src["来源命中"])

    def test_load_testset_records_variants(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.json"
            p.write_text(json.dumps([_sample_record()]), encoding="utf-8")
            self.assertEqual(len(ev._load_testset_records(p)), 1)
            p.write_text(json.dumps({"测试集": [_sample_record()]}), encoding="utf-8")
            self.assertEqual(len(ev._load_testset_records(p)), 1)
            with self.assertRaises(FileNotFoundError):
                ev._load_testset_records(Path(td) / "missing.json")

    def test_save_report_preserves_source_fields_and_valid_counts(self):
        rec = _sample_record()
        testset = ev._zh_records_to_testset([rec])
        scores = {
            "metric_means": {
                "faithfulness": 0.8,
                "context_recall": None,
                "context_precision": 0.5,
                "answer_relevancy": 0.7,
            },
            "metric_valid_counts": {
                "faithfulness": 1,
                "context_recall": 0,
                "context_precision": 1,
                "answer_relevancy": 1,
            },
            "source_hit_rate": 1.0,
            "source_hit_count": 1,
            "source_total": 1,
            "per_sample": [{
                "user_input": rec["问题"],
                "response": "系统回答",
                "retrieved_contexts": ["检索上下文"],
                "reference": rec["参考答案"],
                "faithfulness": 0.8,
                "context_recall": None,
                "context_precision": 0.5,
                "answer_relevancy": 0.7,
                "来源文档": rec["来源文档"],
                "来源路径": rec["来源路径"],
                "父块ID": rec["父块ID"],
                "来源命中": True,
                "来源排名": 1,
                "检索文档列表": [rec["来源路径"]],
                "回答耗时ms": 123,
            }],
        }
        with tempfile.TemporaryDirectory() as td:
            path = ev.save_report(
                scores,
                testset,
                output_dir=Path(td),
                testset_records=[rec],
                extra={"测试集路径": "t.json", "抽样种子": 42},
            )
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["样本数量"], 1)
        self.assertEqual(report["来源命中率"], 1.0)
        self.assertEqual(report["指标有效样本数"]["上下文召回率 (context_recall)"], 0)
        self.assertEqual(report["配置"]["抽样种子"], 42)
        self.assertEqual(report["测试集"][0]["来源路径"], rec["来源路径"])
        detail = report["样本明细"][0]
        self.assertEqual(detail["来源路径"], rec["来源路径"])
        self.assertTrue(detail["来源命中"])
        self.assertEqual(detail["回答耗时ms"], 123)


if __name__ == "__main__":
    unittest.main(verbosity=2)
