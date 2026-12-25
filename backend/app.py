"""知页完整后端入口：Bearer Token 鉴权 + 混合检索(Qdrant+Rerank) + 三级降级路由 + LangGraph + MCP + 同源前端托管。"""

import asyncio
import hashlib
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

import aiosqlite
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from backend.agent.graph import build_support_graph, clean
from backend.agent.mcp_client import call_ticket_mcp
from backend.agent.router import route_intent, stream_rag_answer
from backend.config import INDEX_DIR, KNOWLEDGE_DIR, MODEL_DIR, PROJECT_ROOT
from backend.knowledge.search import PassageSearcher

DEFAULT_ORIG_EMBEDDINGS = Path(
    os.getenv("ZHIYE_EMBEDDINGS_DIR", str(PROJECT_ROOT.parent / "enterprise-knowledge-rag" / "data" / "embeddings"))
)
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
COMMANDS = {"取消", "取消提交", "已解决", "重新开始", "查询工单", "重试提交", "确认提交", "创建工单", "提交工单", "转人工", "建单"}
SESSION_TTL_SECONDS = 86400

_search_lock = Lock()
_bearer = HTTPBearer()


def resolve_model_dir(local_dir: Path, fallback_name: str) -> Path:
    if (local_dir / "model.onnx").is_file():
        return local_dir
    return DEFAULT_ORIG_EMBEDDINGS / fallback_name


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@asynccontextmanager
async def lifespan(app: FastAPI):
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_model_dir(MODEL_DIR, "bge-m3-int8")
    reranker_dir = resolve_model_dir(KNOWLEDGE_DIR / "models" / "reranker-v2-m3-int8", "reranker-v2-m3-int8")
    searcher = PassageSearcher(index_dir=INDEX_DIR, model_dir=model_dir, reranker_dir=reranker_dir)

    def locked_search(query: str, top_k: int) -> list[dict]:
        with _search_lock:
            return searcher.search(query, top_k=top_k)

    sessions_db = KNOWLEDGE_DIR / "sessions.sqlite3"
    graph_db = KNOWLEDGE_DIR / "graph_sessions.sqlite3"
    async with (
        aiosqlite.connect(str(sessions_db)) as db,
        AsyncSqliteSaver.from_conn_string(str(graph_db)) as saver,
    ):
        await db.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, digest TEXT NOT NULL, expires REAL NOT NULL)"
        )
        await db.commit()
        app.state.db = db
        app.state.agent = build_support_graph(locked_search, ticket_fn=call_ticket_mcp).compile(checkpointer=saver)
        app.state.locks = [asyncio.Lock() for _ in range(64)]
        try:
            yield
        finally:
            searcher.close()


app = FastAPI(title="手搓知页 · OBS Agentic RAG", lifespan=lifespan)


class TurnRequest(BaseModel):
    message: str = Field(min_length=1, max_length=380)
    draft: str | None = None


async def verify_session(
    thread: str,
    auth: HTTPAuthorizationCredentials = Depends(_bearer),
) -> str:
    rows = await app.state.db.execute_fetchall(
        "SELECT 1 FROM sessions WHERE id=? AND digest=? AND expires>?",
        (thread, _token_digest(auth.credentials), time.time()),
    )
    if not rows:
        raise HTTPException(403, "会话无效或已过期")
    return thread


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/manual/obs-faq.pdf")
async def get_default_manual_pdf():
    return await get_manual_pdf("对象存储服务 OBS 常见问题.pdf")


@app.get("/manual/{filename}")
async def get_manual_pdf(filename: str):
    # 防止路径穿越：只允许读取单层 .pdf 文件（先查本地 raw，再回退只读原仓 obs 目录）
    if Path(filename).name != filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "非法文件名")
    candidates = [
        KNOWLEDGE_DIR / "raw" / filename,
        PROJECT_ROOT.parent / "enterprise-knowledge-rag" / "data" / "knowledge" / "obs" / filename,
    ]
    pdf_path = next((p for p in candidates if p.is_file()), None)
    if pdf_path is None:
        raise HTTPException(404, f"未找到本地手册：{filename}")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        headers={"Content-Disposition": "inline"},
    )


@app.post("/sessions")
async def create_session():
    thread = str(uuid4())
    token = secrets.token_urlsafe(32)
    await app.state.db.execute(
        "INSERT INTO sessions(id, digest, expires) VALUES(?, ?, ?)",
        (thread, _token_digest(token), time.time() + SESSION_TTL_SECONDS),
    )
    await app.state.db.commit()
    return {"thread": thread, "token": token}


@app.post("/sessions/{thread}/chat")
async def session_chat(thread: str, turn: TurnRequest, _owner: str = Depends(verify_session)):
    async with app.state.locks[hash(thread) % 64]:
        agent = app.state.agent
        config = {"configurable": {"thread_id": thread}}
        state = await agent.aget_state(config)
        pending = any(t.interrupts for t in state.tasks)
        text = clean(turn.message)
        trace = {"source": "command", "tool": text if text in COMMANDS else "search_manual"}

        if pending:
            if turn.draft != state.values.get("request_id") or text not in {"确认提交", "取消"}:
                raise HTTPException(409, "请核对当前草稿版本并回复「确认提交」或「取消」")
            payload = Command(resume=text)
            trace["tool"] = "create_ticket + read_ticket" if text == "确认提交" else "cancel"
        else:
            if turn.draft or text == "确认提交":
                raise HTTPException(409, "草稿已失效")
            if text.startswith(("记住环境 ", "忘记偏好")):
                trace["tool"] = "memory"
            elif text.startswith("上次的问题"):
                trace["tool"] = "search_manual"
            elif text not in COMMANDS and not state.values.get("retry"):
                trace = await route_intent(text)
            payload = {"messages": [("user", text)], "selection": trace["tool"]}

        result = await agent.ainvoke(payload, config)
        interrupts = result.get("__interrupt__")
        if interrupts:
            return {
                "reply": interrupts[0].value,
                "draft": result.get("request_id"),
                "route": trace,
                "environment": result.get("environment", ""),
            }
        return {
            "reply": result["messages"][-1].content,
            "draft": None,
            "route": trace,
            "environment": result.get("environment", ""),
        }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/sessions/{thread}/chat/stream")
async def session_chat_stream(thread: str, turn: TurnRequest, _owner: str = Depends(verify_session)):
    async def generate():
        async with app.state.locks[hash(thread) % 64]:
            agent = app.state.agent
            config = {"configurable": {"thread_id": thread}}
            state = await agent.aget_state(config)
            pending = any(t.interrupts for t in state.tasks)
            text = clean(turn.message)
            trace = {"source": "command", "tool": text if text in COMMANDS else "search_manual"}

            if pending:
                if turn.draft != state.values.get("request_id") or text not in {"确认提交", "取消"}:
                    yield _sse("error", {"message": "请核对当前草稿版本并回复「确认提交」或「取消」"})
                    return
                payload = Command(resume=text)
                trace["tool"] = "create_ticket + read_ticket" if text == "确认提交" else "cancel"
                yield _sse("stage", {"text": "正在通过 MCP 写入并回查 SQLite 工单..." if text == "确认提交" else "正在取消工单草稿..."})
            else:
                if turn.draft or text == "确认提交":
                    yield _sse("error", {"message": "草稿已失效"})
                    return
                if text.startswith(("记住环境 ", "忘记偏好")):
                    trace["tool"] = "memory"
                elif text.startswith("上次的问题"):
                    trace["tool"] = "search_manual"
                elif text not in COMMANDS and not state.values.get("retry"):
                    yield _sse("stage", {"text": "1/2 正在进行意图路由..."})
                    trace = await route_intent(text)
                    yield _sse("stage", {"text": f"1/2 路由完成：{trace['source']} / {trace['tool']} ({trace.get('ms', 0)}ms)"})
                payload = {"messages": [("user", text)], "selection": trace["tool"]}

                step_hint = {
                    "search_manual": "2/2 正在执行 BGE-M3 + BM25 混合检索与重排...",
                    "draft_ticket": "2/2 正在生成工单草稿并挂起确认...",
                    "read_ticket": "2/2 正在通过 MCP 回查本地工单...",
                }.get(trace["tool"])
                if step_hint:
                    yield _sse("stage", {"text": step_hint})

            result = await agent.ainvoke(payload, config)
            interrupts = result.get("__interrupt__")
            reply_text = interrupts[0].value if interrupts else result["messages"][-1].content
            draft_id = result.get("request_id") if interrupts else None

            sources = result.get("sources") or []
            if not interrupts and trace["tool"] == "search_manual" and sources:
                yield _sse("stage", {"text": "3/3 正在基于手册证据流式生成排查建议..."})
                try:
                    async for token in stream_rag_answer(
                        result.get("issue", text),
                        sources,
                        result.get("environment", ""),
                    ):
                        yield _sse("delta", {"text": token})
                    tail = (
                        "\n\n---\n页面显示什么错误码？没有时回复「无错误码」。"
                        if result.get("pending")
                        else "\n\n---\n仍未解决可选择「创建工单」，提交前会展示草稿。"
                    )
                    yield _sse("delta", {"text": tail})
                except Exception:
                    yield _sse("delta", {"text": reply_text})
            else:
                yield _sse("delta", {"text": reply_text})

            yield _sse("done", {
                "draft": draft_id,
                "route": trace,
                "environment": result.get("environment", ""),
            })

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# 生产 / Docker 模式：同源托管构建好的 Vue 静态页面
if (FRONTEND_DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
