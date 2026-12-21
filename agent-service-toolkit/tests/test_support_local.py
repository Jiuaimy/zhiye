"""Run with .venv/Scripts/python.exe tests/test_support_local.py."""
import os
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "agents"))
import support_agent as support
import ticket_server

ORIGINAL_RETRIEVE = support.retrieve


class SupportTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.path = str(Path(temp) / "test.sqlite3")
        self.enterContext(patch.dict(os.environ, SUPPORT_DB=self.path))
        self.lookup = self.enterContext(patch.object(
            support, "retrieve", AsyncMock(return_value=("evidence", "page 92"))))
        self.agent = support.graph.compile(checkpointer=InMemorySaver())
        self.config = {"configurable": {"thread_id": str(uuid4())}}

    async def ask(self, text, resume=False):
        data = Command(resume=text) if resume else {"messages": [("user", text)]}
        return await self.agent.ainvoke(data, self.config)

    async def test_cancel(self):
        self.assertTrue((await self.ask("分享链接打不开"))["pending"])
        self.assertFalse((await self.ask("403"))["pending"])
        draft = await self.ask("创建工单")
        self.assertIn("403", draft["__interrupt__"][0].value)
        await self.ask("取消", True)
        await self.ask("确认提交")
        self.assertFalse(Path(self.path).exists())

    async def test_mcp_verify_and_duplicate(self):
        await self.ask("上传报错 AccessDenied")
        await self.ask("创建工单")
        result = await self.ask("确认提交", True)
        self.assertIn("OBS-00001", result["messages"][-1].content)
        await self.ask("确认提交")
        fields = dict(thread=self.config["configurable"]["thread_id"],
                      request_id=result["request_id"], issue=result["issue"],
                      evidence=result["evidence"])
        replay = await support.asyncio.to_thread(support.run_stdio, fields, True)
        self.assertEqual(replay["id"], 1)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM tickets").fetchone()[0], 1)
        self.assertEqual(ticket_server.read_ticket("another", result["request_id"]), {})
        with self.assertRaises(ValueError):
            ticket_server.create_ticket(**{**fields, "issue": "changed"})

    async def test_lost_response(self):
        await self.ask("OBS 上传问题")
        await self.ask("创建工单")

        def lose_response(fields, write):
            ticket_server.create_ticket(**fields)
            raise TimeoutError()

        with patch.object(support, "run_stdio", lose_response), self.assertLogs(level="ERROR"):
            failed = await self.ask("确认提交", True)
        self.assertTrue(failed["retry"])
        verified = await self.ask("重试提交")
        self.assertEqual(verified["request_id"], failed["request_id"])
        self.assertFalse(verified["retry"])
        self.assertIn("OBS-00001", verified["messages"][-1].content)

    async def test_lookup_failure(self):
        self.lookup.side_effect = support.httpx.ReadTimeout("simulated")
        reply = await self.ask("分享链接 https://example.test/?signature=private")
        self.assertEqual(reply["evidence"], "检索不可用")
        self.assertNotIn("private", reply["issue"])
        self.assertFalse(Path(self.path).exists())

    async def test_memory_scope_and_reset(self):
        await self.ask("记住环境 Windows")
        await self.ask("上传失败")
        await self.ask("403")
        self.assertEqual(self.lookup.await_args.args[0], "Windows 上传失败；403")
        await self.ask("已解决")
        await self.ask("上次的问题重现")
        self.assertIn("上传失败", self.lookup.await_args.args[0])
        await self.ask("忘记偏好")
        await self.ask("归档指南")
        self.assertEqual(self.lookup.await_args.args[0], "归档指南")
        for _ in range(5):
            state = await self.ask("那下一步怎么做")
        self.assertEqual(len(state["recent"]), 3)

    async def test_refinement_budget(self):
        # Exercise the real retrieval function with only the HTTP boundary replaced.
        hits = [dict(title="OBS", section="第 7 页", text="历史版本 删除标记")]
        with patch.object(support, "search_manual", AsyncMock(side_effect=[[], hits])) as search:
            records = []
            result, _ = await ORIGINAL_RETRIEVE("误删对象", records)
            self.assertEqual(search.await_count, 2)
            self.assertIn("删除标记", result)
            self.assertEqual([r["hits"] for r in records], [0, 1])

    async def test_hybrid_fallback(self):
        with patch.dict(os.environ, SUPPORT_RETRIEVAL="hybrid"), patch.object(
            support, "search_manual", AsyncMock(side_effect=[support.httpx.ReadTimeout("test"), []])
        ):
            records = []
            _, evidence = await ORIGINAL_RETRIEVE("上传问题", records)
            self.assertEqual(evidence, "未命中")
            self.assertEqual([r["method"] for r in records], ["hybrid", "keyword"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
