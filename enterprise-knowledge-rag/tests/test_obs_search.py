"""CPU-only regression checks; no model or evaluation labels needed."""
import unittest
from unittest.mock import patch
from collections import Counter
from math import log1p
import numpy as np
import vector_search as v
from rag import Chunk


class SearchTests(unittest.TestCase):
    def setUp(self):
        v._bm25_index.cache_clear()

    def test_postings_match_bm25_and_invalidate(self):
        texts = ["登录登录 failed", "登录 403", "跨域", ""]
        counts = [Counter(v.tokenize(text)) for text in texts]
        avg = sum(sum(c.values()) for c in counts) / len(counts)
        for query in ("登录", "登录 403", "failed 登录 403", "未命中"):
            scores, terms = v.bm25_scores(query, texts)
            expected = []
            for c in counts:
                norm = 1.5 * (0.25 + 0.75 * sum(c.values()) / avg)
                score = 0
                for term in terms:
                    df = sum(term in other for other in counts)
                    score += log1p((4 - df + .5) / (df + .5)) * 2.5 * c[term] / (c[term] + norm)
                expected.append(score)
            np.testing.assert_allclose(scores, expected)
        self.assertEqual(v._bm25_index.cache_info().hits, 3)
        texts[0] = "其他"
        self.assertEqual(v.bm25_scores("登录", texts)[0][0], 0)
        self.assertEqual(v._bm25_index.cache_info().misses, 2)

    def test_synonyms(self):
        for text, term in [("日志定期清理", "生命周期"), ("从归档层取回资料", "恢复"),
                           ("多个文件能否一起下载", "批量下载"), ("REST API 怎么下载", "GetObject")]:
            self.assertIn(term, v.obs_query(text))
        for text in ("合规归档要求保留", "下载一个文件", "账号到期", "如何上传文件"):
            self.assertEqual(text, v.obs_query(text))

    def test_dense_budget_and_rerank(self):
        chunks = [Chunk(str(i), "章节", str(i//3), "对象 文件", "obs") for i in range(90)]
        calls=[]
        def embed(texts):
            calls.append(len(texts))
            return np.ones((len(texts),3))
        trace={}
        with patch.dict(v.os.environ, OBS_VECTOR_BACKEND="memory"), patch.object(v,"embed", side_effect=embed), patch.object(v,"get_model") as model:
            model.return_value.run.side_effect=lambda items: np.arange(len(items))
            v._document_matrix.cache_clear()
            try:
                result=v.retrieve_hybrid("对象",chunks,5,trace=trace)
            finally:
                v._document_matrix.cache_clear()
        self.assertEqual(calls,[1,30,12])
        self.assertEqual(len(result),5)
        self.assertEqual(len(set(trace["rrf"])),16)
        self.assertTrue(set(trace["bm25"][:4]) <= set(trace["rrf"]))
        self.assertEqual(trace["reranked"][:5],[m.chunk for m in result])

    def test_operation_heading_and_unrelated_matches(self):
        chunks = [
            Chunk("API参考", "", "a", "下载", "obs", topic="下载对象-GetObject"),
            Chunk("Java", "", "b", "下载", "obs", topic="下载对象-GetObject"),
            Chunk("用户指南", "", "c", "栅栏", "obs", topic="删除桶"),
            Chunk("Java", "", "d", "下载", "obs", topic="多版本控制"),
        ]
        scores = np.arange(1,5)
        def pick(question):
            return v.operation_candidate(v.obs_query(question),chunks,scores)
        self.assertEqual(pick("REST API 如何下载文件"),0)
        self.assertEqual(pick("如何删除这个桶"),2)
        self.assertIsNone(pick("多版本如何开启"))
        self.assertIsNone(pick("删除桶中的某个对象"))
        self.assertIsNone(pick("REST API 能获取什么"))

    def test_lexical_reserve_is_unique_and_bounded(self):
        chunks = [Chunk("工具", "", str(i), "批量下载", "obs") for i in range(10)]
        trace = {}
        with patch.object(v, "dense_candidates", return_value=[]), patch.object(v, "get_model") as model:
            model.return_value.run.side_effect = [np.arange(i,min(i+4,10)) for i in range(0,10,4)]
            result = v.retrieve_hybrid("一次下载多个文件", chunks, 5, trace=trace)
        self.assertEqual([m.chunk.url for m in result], ["9","8","7","0","1"])
        self.assertEqual([m.chunk for m in result],trace["final"])

