"""通过 MCP stdio 提供本地 SQLite 工单工具。"""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from mcp.server.mcpserver import MCPServer

server = MCPServer("OBS support")
DEFAULT_DB = Path(__file__).resolve().parents[2] / "knowledge" / "tickets.sqlite3"


def connect() -> sqlite3.Connection:
    db_path = Path(os.getenv("SUPPORT_DB", str(DEFAULT_DB)))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(db_path), timeout=5)
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY,
            request_id TEXT UNIQUE NOT NULL,
            thread TEXT NOT NULL,
            issue TEXT NOT NULL,
            evidence TEXT NOT NULL,
            created TEXT DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT '待处理'
        )"""
    )
    return db


@server.tool()
def create_ticket(thread: str, request_id: str, issue: str, evidence: str) -> dict:
    """按唯一 request_id 幂等创建一条本地工单。"""
    UUID(request_id)
    if not thread or not issue.strip() or len(issue) > 800 or len(evidence) > 600:
        raise ValueError("Invalid ticket fields")
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO tickets(thread,request_id,issue,evidence) VALUES(?,?,?,?) "
            "ON CONFLICT(request_id) DO NOTHING",
            (thread, request_id, issue, evidence),
        )
        row = db.execute("SELECT * FROM tickets WHERE request_id=?", (request_id,)).fetchone()
        if (row["thread"], row["issue"], row["evidence"]) != (thread, issue, evidence):
            raise ValueError("Request ID already used for another draft")
        return dict(row)


@server.tool()
def read_ticket(thread: str, request_id: str) -> dict:
    """按会话 ID + 请求号回查工单，防跨会话越权。"""
    with closing(connect()) as db:
        row = db.execute(
            "SELECT * FROM tickets WHERE thread=? AND request_id=?",
            (thread, request_id),
        ).fetchone()
        return dict(row) if row else {}


if __name__ == "__main__":
    server.run(transport="stdio")