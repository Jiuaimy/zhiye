"""MCP stdio 客户端：写入后强制回查核验，对照原 support_agent.py 的 exchange/run_stdio。"""

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).resolve().with_name("ticket_server.py")


async def _exchange(fields: dict, write: bool) -> dict:
    env = {"PYTHONUTF8": "1"}
    if os.getenv("SUPPORT_DB"):
        env["SUPPORT_DB"] = os.environ["SUPPORT_DB"]
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)], env=env)
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        if write:
            res = await session.call_tool("create_ticket", fields)
            if res.is_error:
                raise RuntimeError("Ticket creation failed")
        res = await session.call_tool(
            "read_ticket",
            {"thread": fields["thread"], "request_id": fields["request_id"]},
        )
        if res.is_error:
            raise RuntimeError("Ticket read failed")
        return res.structured_content or json.loads(res.content[0].text)


def call_ticket_mcp(fields: dict, write: bool) -> dict:
    """同步封装：Windows 上显式使用 ProactorEventLoop 支持 stdio 子进程。"""
    factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=factory) as runner:
        row = runner.run(asyncio.wait_for(_exchange(fields, write), timeout=20))
    if write and (not row or any(row.get(k) != v for k, v in fields.items())):
        raise RuntimeError("Ticket verification failed after write")
    return row