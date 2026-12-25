"""OBS 客服 LangGraph 状态机：对照原 agent-service-toolkit/src/agents/support_agent.py。"""

import re
import time
from typing import Callable
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt


class SupportState(MessagesState, total=False):
    environment: str
    resolved: list[str]
    recent: list[str]
    search_log: list[dict]
    selection: str
    issue: str
    evidence: str
    sources: list[dict]
    pending: bool
    request_id: str
    action: str
    retry: bool


def reply(text: str, **changes) -> dict:
    return {"messages": [AIMessage(content=text)], "action": "end", **changes}


def clean(text: str) -> str:
    """脱敏链接与凭据，防止把敏感 token 写入工单或日志。"""
    text = re.sub(
        r"(?i)https?://\S+|(?:signature|token|secret|accesskey)\s*[:=]\s*\S+",
        "[已隐藏]",
        text,
    )
    return " ".join(text.split())[:380]


def refine(issue: str, sources: list[dict]) -> str:
    """检查前 2 条证据是否缺少关键锚点，缺少则给出补检查询词。"""
    body = " ".join(src["text"] for src in sources[:2])
    for pattern, anchor, query in (
        (r"误删|删错", r"删除标记", "多版本 删除标记 恢复已删除对象"),
        (r"分享|链接", r"临时URL|分享链接|有效期", "分享对象 临时URL 过期 权限"),
        (r"403|AccessDenied", r"AccessDenied|403", "403 AccessDenied 权限排查"),
        (r"归档", r"恢复", "归档对象 恢复 取回"),
    ):
        if re.search(pattern, issue, re.I) and not re.search(anchor, body, re.I):
            return query
    return "OBS " + issue if not sources else ""


def build_support_graph(
    search_fn: Callable[[str, int], list[dict]],
    ticket_fn: Callable[[dict, bool], dict] | None = None,
) -> StateGraph:
    """构建支持多轮记忆、最多一次补检和 interrupt 人工确认的状态图。"""

    def retrieve(issue: str, records: list[dict]) -> tuple[str, str, list[dict]]:
        query = issue
        sources: list[dict] = []
        for _attempt in range(2):  # 最多首检 + 补检 1 次
            start = time.monotonic()
            hits = search_fn(query[:500], 5)
            records.append({"query": query, "hits": len(hits), "ms": round(1000 * (time.monotonic() - start))})
            if hits and (not sources or not refine(issue, hits)):
                sources = hits
            query = refine(issue, sources)
            if not query:
                break

        if not sources:
            return "没有找到相关手册依据。", "未命中", []

        refs, lines = [], []
        for src in sources[:2]:
            label = f"{src['title']} · {src['section']}"
            refs.append(label)
            snippet = src["text"][:140].replace("\n", " ")
            lines.append(f"**{label}**\n> {snippet}...")
        note = "关键条件未核实" if refine(issue, sources) else "需核对适用条件"
        return f"**知页检索结果** · 混合检索与重排 · {note}\n\n" + "\n\n".join(lines), "；".join(refs), sources

    def route(state: SupportState) -> dict:
        text = clean(state["messages"][-1].content)

        # 1. 环境偏好记忆
        if text.startswith("记住环境 "):
            env = text.removeprefix("记住环境 ").strip()
            if env not in {"Windows", "Linux", "macOS", "OBS Browser+", "obsutil", "控制台"}:
                return reply("请选择 Windows、Linux、macOS、OBS Browser+、obsutil 或控制台。")
            return reply("已记录环境：" + env, environment=env)
        if text == "忘记偏好":
            return reply("后续检索将不再使用已记录的环境和已解决问题。", environment="", resolved=[])

        # 2. 结束/已解决（写入最近 3 条已解决摘要）
        if text in {"取消", "取消提交", "已解决", "重新开始"}:
            resolved = state.get("resolved", [])
            if text == "已解决" and state.get("issue"):
                resolved = [*resolved, state["issue"][:96]][-3:]
            return reply(
                "已结束本次排查。",
                issue="", pending=False, retry=False, request_id="",
                resolved=resolved, recent=[], evidence="",
            )

        # 3. 查工单 / 拟工单分支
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

        # 4. 多轮追问拼接 + 缺错误码判断 + 检索与补检
        follow = state.get("pending") or re.match(r"^(那|还是|刚才|继续|仍然|这个)", text)
        recent = state.get("recent", [])[-2:] if follow else []
        if text.startswith("上次的问题") and state.get("resolved"):
            recent = [state["resolved"][-1]]
        if state.get("pending") and not recent and state.get("issue"):
            recent = [state["issue"]]
        recent = [*recent, text]
        issue = "；".join([s[:50] for s in recent[:-1]] + [text])

        missing_code = bool(
            re.search(r"打不开|失败|报错|无法|拒绝", issue)
            and not state.get("pending")
            and not re.search(r"\b[45]\d\d\b|AccessDenied|无错误码|没有错误码", issue, re.I)
        )
        records: list[dict] = []
        query = (state.get("environment", "") + " " + issue).strip()
        result, evidence, sources = retrieve(query, records)

        if "分享" in issue or "链接" in issue:
            result += "\n\n请核对链接有效期、复制是否完整及分享权限。仅凭现象无法确定原因。"
        result += (
            "\n\n页面显示什么错误码？没有时回复「无错误码」。"
            if missing_code
            else "\n\n仍未解决可选择「创建工单」，提交前会展示草稿。"
        )
        return reply(
            result,
            issue=issue, evidence=evidence, sources=sources, pending=missing_code,
            recent=recent, search_log=records, request_id="", retry=False,
        )

    def review(state: SupportState) -> dict:
        prompt = (
            f"**工单草稿** · {state['request_id'][:8]}\n\n"
            f"问题：{state['issue']}\n\n"
            f"依据：{state['evidence']}\n\n"
            "仅写入本机。回复「确认提交」或「取消」。"
        )
        decision = interrupt(prompt)
        history = [AIMessage(content=prompt), HumanMessage(content=decision)]
        if decision.strip() != "确认提交":
            return {
                "messages": history + [AIMessage(content="已取消草稿，未写入工单。")],
                "request_id": "",
                "action": "end",
            }
        return {"messages": history, "action": "write"}

    def ticket(state: SupportState, config) -> dict:
        fields = {
            "thread": config["configurable"]["thread_id"],
            "request_id": state["request_id"],
            "issue": state["issue"],
            "evidence": state["evidence"],
        }
        write = state["action"] == "write"
        if ticket_fn is None:
            # 阶段 4 占位：阶段 5 将替换为真正的 MCP + SQLite 读写与回查
            return reply(
                f"[阶段4占位] 准备{'写入并回查' if write else '查询'}工单，"
                f"请求号 `{fields['request_id']}`，问题：{fields['issue']}",
                retry=False,
            )
        row = ticket_fn(fields, write)
        return reply(
            f"已回查本地工单 **OBS-{row['id']:05d}** · {row['status']}\n\n"
            f"{row['issue']}\n\n请求号 `{row['request_id']}`",
            retry=False,
        )

    builder = StateGraph(SupportState)
    builder.add_node("route", route)
    builder.add_node("review", review)
    builder.add_node("ticket", ticket)
    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route",
        lambda s: s["action"],
        {"end": END, "review": "review", "read": "ticket", "write": "ticket"},
    )
    builder.add_conditional_edges("review", lambda s: s["action"], {"end": END, "write": "ticket"})
    builder.add_edge("ticket", END)
    return builder