"""Single-worker loopback gateway. Server-issued credentials bind one conversation."""
import asyncio
import json
import httpx
import hashlib
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import aiosqlite
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent / "agents"))
from support_agent import clean, graph
from support_router import choose


@asynccontextmanager
async def lifespan(app):
    home = Path(os.getenv("SUPPORT_HOME", ".support"))
    home.mkdir(exist_ok=True)
    os.environ["SUPPORT_DB"] = str((home / "tickets.sqlite3").resolve())
    async with aiosqlite.connect(home / "sessions.db") as db, AsyncSqliteSaver.from_conn_string(
        str(home / "graph.db")
    ) as saver:
        await db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, digest TEXT, expires INT)")
        await db.execute("CREATE TABLE IF NOT EXISTS events (id TEXT, data TEXT)")
        await db.commit()
        app.state.db = db
        app.state.agent = graph.compile(checkpointer=saver)
        app.state.locks = [asyncio.Lock() for _ in range(64)]
        yield


app = FastAPI(title="知页 OBS 支持", lifespan=lifespan)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


@app.post("/sessions")
async def new_session():
    token, thread = secrets.token_urlsafe(32), str(uuid4())
    db = app.state.db
    await db.execute("INSERT INTO sessions VALUES(?,?,?)", (thread, digest(token), time.time()+86400))
    await db.commit()
    return dict(thread=thread, token=token)


async def owned(thread: str, auth: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    rows = await app.state.db.execute_fetchall(
        "SELECT 1 FROM sessions WHERE id=? AND digest=? AND expires>?",
        (thread, digest(auth.credentials), time.time()))
    if not rows:
        raise HTTPException(403, "会话无效或已过期")
    return thread


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=380)
    draft: str | None = None


@app.get("/sessions/{thread}")
async def history(thread: str, owner: str = Depends(owned)):
    state = await app.state.agent.aget_state({"configurable": {"thread_id": thread}})
    items = [(m.type, m.content) for m in state.values.get("messages", [])]
    pending = [i.value for t in state.tasks for i in t.interrupts]
    if pending:
        items.append(("ai", pending[0]))
    rows = await app.state.db.execute_fetchall("SELECT data FROM events WHERE id=? ORDER BY rowid", (thread,))
    return dict(messages=items, environment=state.values.get("environment", ""),
                resolved=state.values.get("resolved", []),
                draft=state.values.get("request_id") if pending else None,
                events=[json.loads(row[0]) for row in rows])





@app.post("/sessions/{thread}/chat")
async def chat(turn: Turn, thread: str, owner: str = Depends(owned)):
    async with app.state.locks[hash(thread) % 64]:
        start = time.monotonic()
        agent = app.state.agent
        config = {"configurable": {"thread_id": thread}}
        state = await agent.aget_state(config)
        pending = any(t.interrupts for t in state.tasks)
        text = clean(turn.message)
        trace = dict(source="command", tool=text if text in COMMANDS else "search_manual")
        if pending:
            if turn.draft != state.values["request_id"] or text not in {"确认提交", "取消"}:
                raise HTTPException(409, "请核对当前草稿版本并确认或取消")
            data = Command(resume=text)
            trace["tool"] = "create_ticket + read_ticket" if text == "确认提交" else "cancel"
        else:
            if turn.draft or text == "确认提交":
                raise HTTPException(409, "草稿已失效")
            if text.startswith(("记住环境 ", "忘记偏好")):
                trace["tool"] = "memory"
            elif text.startswith("上次的问题"):
                trace["tool"] = "search_manual"
            elif text not in COMMANDS and not state.values.get("retry"):
                try:
                    trace = await choose(text)
                except (ValueError, TypeError, IndexError, KeyError, httpx.HTTPError):
                    trace = dict(source="fallback", tool="search_manual")
            data = {"messages": [("user", text)], "selection": trace["tool"]}
        result = await agent.ainvoke(data, config)
        interrupts = result.get("__interrupt__")
        content = interrupts[0].value if interrupts else result["messages"][-1].content
        if trace["tool"] == "search_manual" and not result.get("retry"):
            trace["retrieval"] = result.get("search_log", [])
        trace.update(total_ms=round((time.monotonic()-start)*1000),
                     outcome="draft" if interrupts else "verified" if content.startswith("已回查")
                     else "unknown" if result.get("retry") else "reply")
        db = app.state.db
        await db.execute("INSERT INTO events VALUES(?,?)", (thread, json.dumps(trace)))
        await db.commit()
        return dict(content=content, draft=result["request_id"] if interrupts else None, trace=trace)




COMMANDS = {"确认提交", "取消", "取消提交", "已解决", "重新开始", "查询工单", "重试提交",
            "创建工单", "提交工单", "转人工", "建单"}


frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
