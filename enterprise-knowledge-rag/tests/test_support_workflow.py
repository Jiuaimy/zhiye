import unittest
from unittest.mock import Mock, call

import httpx
from openai import APIConnectionError

from rag import Chunk, Match
from support_workflow import INSUFFICIENT, build_support_workflow


def evidence(title: str) -> Match:
    return Match(Chunk(title=title, section="第 3 页", url="/file", text=title), 1, ())


class SupportWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.search = Mock(return_value=[evidence("第一次检索")])
        self.answer = Mock(return_value="请检查访问权限。[1]")
        self.rewrite = Mock(return_value="OBS 文件下载权限")
        self.workflow = build_support_workflow(self.search, self.answer, self.rewrite)

    def run_workflow(self, generate=True):
        return self.workflow.invoke({
            "question": "文件打不开", "query": "文件打不开", "scope": "obs",
            "retrieval": "hybrid", "top_k": 3, "generate": generate, "rewritten": False,
        })["result"]

    def test_evidence_only_skips_the_model(self):
        result = self.run_workflow(generate=False)
        self.assertEqual(result["mode"], "evidence")
        self.assertEqual(result["sources"][0]["section"], "第 3 页")
        self.answer.assert_not_called()
        self.rewrite.assert_not_called()

    def test_rewrite_preserves_scope_and_uses_second_sources(self):
        old = [evidence("首次检索")]
        new = [evidence("改写后检索")]
        self.search.side_effect = [old, new]
        self.answer.side_effect = [INSUFFICIENT, "请检查访问权限。[1]"]
        result = self.run_workflow()
        self.assertEqual(result["mode"], "rag")
        self.assertEqual(result["sources"][0]["title"], "改写后检索")
        self.assertEqual(self.search.call_args_list, [
            call("文件打不开", "obs", "hybrid", 3),
            call("OBS 文件下载权限", "obs", "hybrid", 3),
        ])
        self.answer.assert_called_with("文件打不开", new)

    def test_rewrite_stops_after_one_retry(self):
        self.answer.return_value = INSUFFICIENT
        self.assertEqual(self.run_workflow()["mode"], "insufficient")
        self.rewrite.assert_called_once()
        self.assertEqual(self.search.call_count, 2)

    def test_empty_search_can_recover(self):
        self.search.side_effect = [[], [evidence("改写后检索")]]
        self.assertEqual(self.run_workflow()["mode"], "rag")
        self.answer.assert_called_once()

    def test_invalid_citations_and_model_failure_fall_back_to_evidence(self):
        self.answer.return_value = "答案 [2]"
        self.assertEqual(self.run_workflow()["mode"], "fallback")
        self.answer.side_effect = APIConnectionError(request=httpx.Request("POST", "http://localhost"))
        self.assertEqual(self.run_workflow()["mode"], "fallback")
        self.rewrite.assert_not_called()
