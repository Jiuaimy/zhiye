"""Local OBS support workflow. Only an explicitly confirmed draft can be written."""
import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from support_excerpt import excerpt

KNOWLEDGE = os.getenv("KNOWLEDGE_URL", "http://127.0.0.1:8782").rstrip("/")
KNOWLEDGE_PUBLIC = os.getenv("KNOWLEDGE_PUBLIC_URL", KNOWLEDGE).rstrip("/")
SERVER = Path(__file__).resolve().parents[1] / "ticket_server.py"
logger = logging.getLogger(__name__)


class SupportState(MessagesState, total=False):
    environment: str
    resolved: list[str]
    recent: list[str]
    search_log: list[dict]
    selection: str
    issue: str
    evidence: str
    pending: bool
    request_id: str
    action: str
    retry: bool


def reply(text, **changes):
    return {"messages": [AIMessage(content=text)], "action": "end", **changes}


def clean(text):
    text = re.sub(r"(?i)https?://\S+|(?:signature|token|secret|accesskey)\s*[:=]\s*\S+",
                  "[已隐藏]", text)
    return " ".join(text.split())[:380]


async def search_manual(client, query, method):
    response = await client.post(KNOWLEDGE + "/api/ask", json={
            "question": query[:500], "scope": "obs", "top_k": 5,
        "retrieval": method, "generate": False,
    })
    response.raise_for_status()
    return response.json()["sources"]


def refine(issue, sources):
    body = " ".join(src["text"] for src in sources[:2])
    for pattern, anchor, query in [
        ("误删|删错", "删除标记", "多版本 删除标记 恢复已删除对象"),
        ("分享|链接", "临时URL|分享链接|有效期", "分享对象 临时URL 过期 权限"),
        ("403|AccessDenied", "AccessDenied|403", "403 AccessDenied 权限排查"),
        ("归档", "恢复", "归档对象 恢复 取回"),
    ]:
        if re.search(pattern, issue, re.I) and not re.search(anchor, body, re.I):
            return query
    return "OBS " + issue if not sources else ""


async def retrieve(issue, records=None):
    records = [] if records is None else records
    mode = os.getenv("SUPPORT_RETRIEVAL", "hybrid")
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
        query = issue
        sources = []
        for attempt in range(2):
            start = time.monotonic()
            try:
                hits = await search_manual(client, query, mode)
            except httpx.HTTPError:
                records.append(dict(method=mode, failed=True, ms=round(1000*(time.monotonic()-start))))
                if not attempt and mode == "hybrid":
                    mode = "keyword"
                    continue
                if sources:
                    break
                raise
            records.append(dict(method=mode, hits=len(hits), ms=round(1000*(time.monotonic()-start))))
            if hits and (not sources or not refine(issue, hits)):
                sources = hits
            query = refine(issue, sources)
            if not query or mode == "keyword":
                break
    label_mode = "混合检索与重排" if mode == "hybrid" else "关键词检索"
    if not sources:
        return "没有找到相关手册依据。", "未命中"
    refs, lines = [], []
    for src in sources[:2]:
        label = f"{src['title']} · {src['section']}"
        refs.append(label)
        url = src.get("download_url") or ""
        page = re.search(r"第\s*(\d+)\s*页", src["section"])
        if url.startswith("/api/knowledge/obs/"):
            fragment = "#page=" + page[1] if page else ""
            label = f"[{label}]({KNOWLEDGE_PUBLIC}{url}{fragment})"
        lines.append(f"{label}\n\n> {excerpt(issue, src['text'])}")
    note = "关键条件未核实" if refine(issue, sources) else "需核对适用条件"
    return f"**知页检索结果** · {label_mode} · {note}\n\n" + "\n\n".join(lines), "；".join(refs)


async def route(state: SupportState):
    text = clean(state["messages"][-1].content)
    if text.startswith("记住环境 "):
        environment = text.removeprefix("记住环境 ").strip()
        if environment not in {"Windows", "Linux", "macOS", "OBS Browser+", "obsutil", "控制台"}:
            return reply("请选择 Windows、Linux、macOS、OBS Browser+、obsutil 或控制台。")
        return reply("已记录环境：" + environment, environment=environment)
    if text == "忘记偏好":
        return reply("后续检索将不再使用已记录的环境和已解决问题。", environment="", resolved=[])
    if text in {"取消", "取消提交", "已解决", "重新开始"}:
        resolved = state.get("resolved", [])
        if text == "已解决" and state.get("issue"):
            resolved = [*resolved, state["issue"][:96]][-3:]
        return reply("已结束本次排查。", issue="", pending=False, retry=False, request_id="",
                     resolved=resolved, recent=[], evidence="")
    if text in {"查询工单", "重试提交"} or state.get("selection") == "read_ticket":
        if not state.get("request_id"):
            return reply("本会话暂无可查询的工单。")
        return {"action": "write" if state.get("retry") and text == "重试提交" else "read"}
    if text == "确认提交":
        return reply("当前没有待确认的草稿。可输入「查询工单」核对上一笔。")
    if text in {"创建工单", "提交工单", "转人工", "建单"} or state.get("selection") == "draft_ticket":
        if not state.get("issue") or state.get("pending"):
            return reply("请先描述 OBS 问题并补充错误码，未知可填「无错误码」。")
        if state.get("request_id"):
            return reply("当前问题已有提交记录，请先查询工单。")
        return {"action": "review", "request_id": str(uuid4())}
    if state.get("retry"):
        return reply("上一笔写入结果未知，请先查询工单或重试提交。")
    if not text:
        return reply("请描述遇到的 OBS 问题。")
    follow = state.get("pending") or re.match(r"^(那|还是|刚才|继续|仍然|这个)", text)
    recent = state.get("recent", [])[-2:] if follow else []
    if text.startswith("上次的问题") and state.get("resolved"):
        recent = [state["resolved"][-1]]
    if state.get("pending") and not recent and state.get("issue"):
        recent = [state["issue"]]
    recent = [*recent, text]
    issue = "；".join([s[:50] for s in recent[:-1]] + [text])
    records = []
    missing = bool(re.search("打不开|失败|报错|无法|拒绝", issue) and
                   not state.get("pending") and
                   not re.search(r"\b[45]\d\d\b|AccessDenied|无错误码|没有错误码", issue, re.I))
    try:
        query = (state.get("environment", "") + " " + issue).strip()
        result, evidence = await retrieve(query, records)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        result, evidence = "知页暂时不可用，未能核对手册。", "检索不可用"
    if "分享" in issue or "链接" in issue:
        result += "\n\n请核对链接有效期、复制是否完整及分享权限。仅凭现象无法确定原因。"
    result += ("\n\n页面显示什么错误码？没有时回复「无错误码」。" if missing else
               "\n\n仍未解决可选择「创建工单」，提交前会展示草稿。")
    return reply(result, issue=issue, evidence=evidence, pending=missing, recent=recent, search_log=records,
                 request_id="", retry=False)


def review(state: SupportState):
    prompt = (f"**工单草稿** · {state['request_id'][:8]}\n\n问题：{state['issue']}\n\n"
              f"依据：{state['evidence']}\n\n仅写入本机。回复「确认提交」或「取消」。")
    decision = interrupt(prompt)
    history = [AIMessage(content=prompt), HumanMessage(content=decision)]
    if decision.strip() != "确认提交":
        return {"messages": history + [AIMessage(content="已取消草稿，未写入工单。")],
                "request_id": "", "action": "end"}
    return {"messages": history, "action": "write"}


async def exchange(fields, write):
    env = {"PYTHONUTF8": "1"}
    if os.getenv("SUPPORT_DB"):
        env["SUPPORT_DB"] = os.environ["SUPPORT_DB"]
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], env=env)
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        if write:
            result = await session.call_tool("create_ticket", fields)
            if result.isError:
                raise RuntimeError("Ticket creation failed")
        result = await session.call_tool("read_ticket", {
            k: fields[k] for k in ("thread", "request_id")
        })
        if result.isError:
            raise RuntimeError("Ticket read failed")
        return result.structuredContent or json.loads(result.content[0].text)


def run_stdio(fields, write):
    # psycopg uses Selector on Windows, but stdio subprocesses require Proactor.
    factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=factory) as runner:
        return runner.run(asyncio.wait_for(exchange(fields, write), 20))


async def ticket(state: SupportState, config: RunnableConfig):
    fields = dict(thread=config["configurable"]["thread_id"], request_id=state["request_id"],
                  issue=state["issue"], evidence=state["evidence"])
    write = state["action"] == "write"
    try:
        row = await asyncio.to_thread(run_stdio, fields, write)
        if not row or any(row.get(k) != v for k, v in fields.items()):
            raise RuntimeError("Ticket not verified")
        return reply(f"已回查本地工单 **OBS-{row['id']:05d}** · {row['status']}\n\n"
                     f"{row['issue']}\n\n请求号 `{row['request_id']}`", retry=False)
    except Exception:
        logger.exception("Ticket verification failed for %s", state["request_id"])
        retry = write or state.get("retry", False)
        return reply("无法核实工单状态。请先查询工单。" +
                     ("也可回复「重试提交」沿用原请求号。" if retry else ""), retry=retry)


graph = StateGraph(SupportState)
graph.add_node("route", route)
graph.add_node("review", review)
graph.add_node("ticket", ticket)
graph.add_edge(START, "route")
graph.add_conditional_edges("route", lambda s: s["action"],
                            {"end": END, "review": "review", "read": "ticket", "write": "ticket"})
graph.add_conditional_edges("review", lambda s: s["action"], {"end": END, "write": "ticket"})
graph.add_edge("ticket", END)
support_agent = graph.compile()

