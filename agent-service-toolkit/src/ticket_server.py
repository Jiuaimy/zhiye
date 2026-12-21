"""Local-only MCP server for the OBS support demo."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from mcp.server.fastmcp import FastMCP

server = FastMCP("OBS support")
DEFAULT_DB = Path(__file__).resolve().parents[1] / "support.sqlite3"


def connect():
    db = sqlite3.connect(os.getenv("SUPPORT_DB", str(DEFAULT_DB)), timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL,
        thread TEXT NOT NULL, issue TEXT NOT NULL, evidence TEXT NOT NULL,
        created TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT DEFAULT '待处理'
    )""")
    return db


@server.tool()
def create_ticket(thread: str, request_id: str, issue: str, evidence: str) -> dict:
    """Create a local ticket once for a confirmed request."""
    UUID(request_id)
    if not thread or not issue.strip() or len(issue) > 800 or len(evidence) > 600:
        raise ValueError("Invalid ticket fields")
    with closing(connect()) as db, db:
        db.execute(
            "INSERT INTO tickets(thread,request_id,issue,evidence) VALUES(?,?,?,?) "
            "ON CONFLICT(request_id) DO NOTHING", (thread, request_id, issue, evidence)
        )
        row = db.execute("SELECT * FROM tickets WHERE request_id=?", (request_id,)).fetchone()
        if (row["thread"], row["issue"], row["evidence"]) != (thread, issue, evidence):
            raise ValueError("Request ID already used for another draft")
        return dict(row)


@server.tool()
def read_ticket(thread: str, request_id: str) -> dict:
    """Look up a ticket by conversation and idempotency key."""
    with closing(connect()) as db:
        row = db.execute("SELECT * FROM tickets WHERE thread=? AND request_id=?",
                         (thread, request_id)).fetchone()
        return dict(row) if row else {}


if __name__ == "__main__":
    server.run(transport="stdio")
