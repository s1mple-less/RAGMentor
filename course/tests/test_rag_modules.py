# 用小规模片段和模拟向量测试切块边界、关键词检索、余弦排序、排名融合和自适应选段。

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p2.bm25 import BM25Index, tokenize
from p3.chunking import chunk_document, chunk_text, parse_knowledge_document
from p2.fusion import rrf_fuse
from p2.pipeline import PipelineConfig, RagPipeline, embed_query
from p2.selector import compute_gap_delta, select_adaptive_candidates


class ChunkingTests(unittest.TestCase):
    # 检查普通句子尽量保持完整，切分结果满足样例的长度限制。
    def test_sentences_respected_and_size_bounded(self):
        text = "第一句内容。" * 30 + "最后一句！"
        chunks = chunk_text(text, chunk_size=60, overlap=12)
        self.assertTrue(all(len(c) <= 72 for c in chunks))
        self.assertIn("最后一句！", "".join(chunks))

    # 检查相邻片段按重叠预算保留上一段末尾的完整句子。
    def test_overlap_carries_previous_sentences(self):
        text = "甲甲甲甲甲。乙乙乙乙乙。丙丙丙丙丙。丁丁丁丁丁。"
        chunks = chunk_text(text, chunk_size=12, overlap=6)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(chunks[i][-6:] in chunks[i + 1] for i in range(len(chunks) - 1)))

    # 确认切块长度无效或重叠预算超限时会报错。
    def test_invalid_parameters_rejected(self):
        for size, overlap in ((0, 0), (10, 10), (10, -1)):
            with self.assertRaises(ValueError):
                chunk_text("测试。", size, overlap)

    # 检查单句超过切块限制时按字符截开。
    def test_long_sentence_hard_split(self):
        chunks = chunk_text("字" * 250, chunk_size=100, overlap=20)
        self.assertEqual(sum(len(c) for c in chunks), 250)

    # 检查知识文件的标题、来源、正文及切块编号。
    def test_parse_and_chunk_document(self):
        document = parse_knowledge_document(
            "标题：测试条目\n来源ID：dev_TEST_0\n\n正文第一句。正文第二句。"
        )
        chunks = chunk_document(document, 100, 20)
        self.assertEqual(chunks[0]["source_id"], "dev_TEST_0")
        self.assertEqual(chunks[0]["chunk_id"], "dev_TEST_0#0")

    # 检查缺少必要头部的文档被拒绝。
    def test_missing_header_rejected(self):
        with self.assertRaises(ValueError):
            parse_knowledge_document("没有头部的文本")


class BM25Tests(unittest.TestCase):
    # 准备已知内容的片段与 BM25 索引，供排序和过滤测试复用。
    def setUp(self):
        self.chunks = [
            {"chunk_id": "a#0", "source_id": "a", "text": "战国无双3主打战史演武和争霸演武两大模式。"},
            {"chunk_id": "b#0", "source_id": "b", "text": "林俊贤在1991年出演人海骄阳。"},
            {"chunk_id": "c#0", "source_id": "c", "text": "罗店镇位于浙江省金华市婺城区。"},
        ]
        self.index = BM25Index(self.chunks)

    # 验证 BM25 将含目标关键词的片段排在首位。
    def test_relevant_chunk_ranked_first(self):
        hits = self.index.search("争霸演武是什么模式", top_k=3)
        self.assertEqual(hits[0]["chunk"]["source_id"], "a")

    # 验证包含数字的查询能匹配相关片段。
    def test_number_query(self):
        hits = self.index.search("1991年林俊贤演了什么", top_k=3)
        self.assertEqual(hits[0]["chunk"]["source_id"], "b")

    # 检查检索结果只来自允许的来源文档。
    def test_source_filter(self):
        hits = self.index.search("争霸演武", top_k=3, source_ids={"b", "c"})
        self.assertTrue(all(h["chunk"]["source_id"] != "a" for h in hits))

    # 检查没有关键词命中时返回空列表。
    def test_no_match_returns_empty(self):
        self.assertEqual(self.index.search("qqqqzzzz", top_k=3), [])

    # 检查分词保留数字和中文内容。
    def test_tokenize_keeps_digits_and_chinese(self):
        tokens = tokenize("1991年，CPU温度3.5%！")
        self.assertIn("1991", tokens)
        self.assertNotIn("，", tokens)


class FusionTests(unittest.TestCase):
    # 检查两路都支持的片段能累加排名贡献。
    def test_rrf_prefers_agreement(self):
        a = {"chunk_id": "a"}
        b = {"chunk_id": "b"}
        c = {"chunk_id": "c"}
        fused = rrf_fuse([[a, b], [b, c]], top_k=3)
        self.assertEqual(fused[0]["chunk"]["chunk_id"], "b")
        self.assertAlmostEqual(fused[0]["rrf_score"], 1 / 62 + 1 / 61)

    # 检查 RRF 返回数量受 top_k 限制。
    def test_rrf_top_k_limit(self):
        chunks = [{"chunk_id": str(i)} for i in range(10)]
        self.assertEqual(len(rrf_fuse([chunks], top_k=4)), 4)

    # 检查只提供一路排名时，融合保留原有先后顺序。
    def test_rrf_single_ranking_order_preserved(self):
        chunks = [{"chunk_id": "x"}, {"chunk_id": "y"}]
        fused = rrf_fuse([chunks], top_k=2)
        self.assertEqual([f["chunk"]["chunk_id"] for f in fused], ["x", "y"])

    # 检查向量召回的相似度能够随融合结果返回。
    def test_vector_score_is_passed_through_fusion(self):
        vector_ranking = [
            {"chunk_id": "a", "vector_score": 0.8},
            {"chunk_id": "b", "vector_score": 0.1},
        ]
        fused = rrf_fuse([vector_ranking], top_k=2)
        self.assertEqual([f["vector_score"] for f in fused], [0.8, 0.1])

    # 检查同一片段先由 BM25 召回时，后续向量分数仍能保留。
    def test_hybrid_ranking_preserves_vector_score(self):
        bm25_ranking = [{"chunk_id": "b"}]
        vector_ranking = [{"chunk_id": "b", "vector_score": 0.9}, {"chunk_id": "a", "vector_score": 0.05}]
        fused = rrf_fuse([bm25_ranking, vector_ranking], top_k=2)
        self.assertEqual([f["vector_score"] for f in fused], [0.9, 0.05])


class AdaptiveSelectionTests(unittest.TestCase):
    # 检查分差为第一段分数减第四段分数，避免方向写反。
    def test_gap_delta_is_top1_minus_top4(self):
        self.assertEqual(compute_gap_delta({"score": 0.9}, {"score": 0.1}), 0.8)
        with self.assertRaises(ValueError):
            compute_gap_delta(None, {"score": 0.1})

    # 检查分差足够大时仅保留首段。
    def test_large_gap_selects_top1(self):
        candidates = [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.1}]
        scores = [0.9, 0.1]
        selected, selected_scores, use_top1, use_top4, gap, gap_delta, reason = select_adaptive_candidates(
            candidates, scores, 4, gap_delta=0.2
        )
        self.assertEqual([item["chunk_id"] for item in selected], ["a"])
        self.assertTrue(use_top1)
        self.assertEqual(gap, 0.8)
        self.assertEqual(reason, "top1_confident_gap_greater_or_equal")

    # 检查分差较小时保留多段候选。
    def test_small_gap_keeps_top_k_candidates(self):
        candidates = [{"chunk_id": "a", "score": 0.55}, {"chunk_id": "b", "score": 0.45}]
        scores = [0.55, 0.45]
        selected, selected_scores, use_top1, use_top4, gap, gap_delta, reason = select_adaptive_candidates(
            candidates, scores, 4, gap_delta=0.2
        )
        self.assertEqual([item["chunk_id"] for item in selected], ["a", "b"])
        self.assertEqual(len(selected_scores), 2)
        self.assertFalse(use_top1)
        self.assertTrue(use_top4)
        self.assertEqual(reason, "top4_used_gap_below_threshold")

    # 检查关闭分差判断时仍按 top_k 控制片段数量。
    def test_disabled_gap_delta_uses_top_k(self):
        candidates = [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.1}]
        scores = [0.9, 0.1]
        selected, selected_scores, use_top1, use_top4, gap, gap_delta, reason = select_adaptive_candidates(
            candidates, scores, 4, gap_delta=0.0
        )
        self.assertEqual([item["chunk_id"] for item in selected], ["a", "b"])
        self.assertEqual(reason, "gap_delta_disabled_or_empty")


class PipelineRetrievalScoreTests(unittest.TestCase):
    def test_query_prefix_and_dimensions(self):
        encoder = Mock()
        encoder.embed.return_value = np.ones((1, 384))
        vector = embed_query(encoder, "金华在哪里？")
        encoder.embed.assert_called_once_with(["金华在哪里？"], prefix="query: ")
        self.assertEqual(vector.shape, (384,))

    def _make_pipeline(self):
        bm25 = Mock()
        bm25.search.return_value = []
        embedder = Mock()
        embedder.embed.return_value = np.array([[0.2, 0.3]], dtype=np.float32)
        vector = Mock()
        vector.search.return_value = [
            {"chunk": {"chunk_id": "a", "source_id": "a", "chunk": "a"}, "score": 0.9, "vector_score": 0.9},
            {"chunk": {"chunk_id": "b", "source_id": "b", "chunk": "b"}, "score": 0.1, "vector_score": 0.1},
        ]
        pipeline = RagPipeline.__new__(RagPipeline)
        pipeline.config = PipelineConfig(retrieval="hybrid", top_k=2)
        pipeline.bm25 = bm25
        pipeline.embedder = embedder
        pipeline.vector = vector
        pipeline.reranker = None
        return pipeline

    # 验证调用 retrieve 后仍能取得对应片段的向量相似度。
    def test_retrieve_passes_vector_score(self):
        result = self._make_pipeline().retrieve("测试问题", source_ids={"a", "b"})
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual(len(result["vector_scores"]), 2)
        self.assertEqual(result["vector_scores"][0], 0.9)
        self.assertEqual(result["vector_scores"][1], 0.1)


if __name__ == "__main__":
    unittest.main()
