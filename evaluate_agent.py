"""Run with python evaluate_agent.py."""

import asyncio
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
from contextlib import closing
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import httpx
from backend.agent import router

output = Path(__file__).with_name("eval_agent_report.json")
report = dict(
    start=datetime.now().astimezone().isoformat(),
    python=sys.version,
    versions={
        k: version(k)
        for k in ["langgraph", "langchain-openai", "openai", "mcp", "fastapi"]
    },
    B1=[],
    B2=[],
    http=[],
    errors={},
)


def save():
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(output)


class Unavailable(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls.append(self.path)
        body = b'{"error":{"message":"injected 503","type":"test"}}'
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


async def routing(server):
    real = router._build_llm
    constructor = router.ChatOpenAI
    url = f"http://127.0.0.1:{server.server_port}"
    local = "http://127.0.0.1:8785/v1"
    os.environ.update(
        CLOUD_LLM_BASE_URL=url + "/cloud/v1",
        CLOUD_LLM_API_KEY="test-only",
        CLOUD_LLM_MODEL="injected",
        LOCAL_LLM_MODEL="obs-qwen",
        LOCAL_LLM_BASE_URL=local,
        CLOUD_LLM_TIMEOUT_SEC="8",
        LOCAL_LLM_TIMEOUT_SEC="12",
    )
    report["B1_method"] = (
        "Loopback HTTP 503, real SDK. switch_ms from route entry to local client construction. total_ms through final rule. Warm local first. Success requires intended fallback source and correct tool with observed request count."
    )
    async with httpx.AsyncClient(trust_env=False) as client:
        try:
            report["local_models"] = [
                x["id"] for x in (await client.get(local + "/models")).json()["data"]
            ]
            await router._invoke_structured(
                real(local, "obs-qwen", "local-no-key", 30),
                "OBS如何上传对象",
                "json_schema",
            )
            report["warmup"] = "ok"
        except Exception as exc:
            report["warmup"] = type(exc).__name__
    questions = [
        ("分享链接打不开怎么办", "search_manual"),
        ("帮我查一下工单进展", "read_ticket"),
        ("麻烦帮我提个工单", "draft_ticket"),
        ("如何申请工单", "search_manual"),
        ("OBS桶怎么创建", "search_manual"),
        ("如何下载文件", "search_manual"),
    ]
    for i, (question, tool) in enumerate(questions):
        # Final two pairs also fail the local endpoint to exercise the terminal fallback.
        target = "local" if i < 4 else "fallback"
        os.environ["LOCAL_LLM_BASE_URL"] = (
            local if target == "local" else url + "/local/v1"
        )
        for retries in [0, 2] if i % 2 == 0 else [2, 0]:
            server.calls = []
            row = dict(
                question=question, expected=tool, target=target, max_retries=retries
            )

            def make(**kwargs):
                if "/cloud/" in kwargs["base_url"]:
                    kwargs["max_retries"] = retries
                else:
                    row["switch_ms"] = (perf_counter() - start) * 1000
                return constructor(**kwargs)

            with patch.object(router, "ChatOpenAI", make):
                start = perf_counter()
                result = await router.route_intent(question)
                row["total_ms"] = (perf_counter() - start) * 1000
            row["attempts"] = server.calls
            row["cloud_calls"] = sum(x.startswith("/cloud/") for x in server.calls)
            row["result"] = result
            row["switched"] = (
                result["source"] == target
                and row["cloud_calls"] == retries + 1
                and (
                    target == "local"
                    or any(x.startswith("/local/") for x in server.calls)
                )
            )
            row["ok"] = row["switched"] and result["tool"] == tool
            report["B1"].append(row)
            save()
            print(
                target,
                retries,
                row["cloud_calls"],
                row.get("switch_ms"),
                result["source"],
                result["tool"],
                flush=True,
            )


def summarize():
    stats = {}
    for target in ["local", "fallback", "all"]:
        for k in [0, 2]:
            rows = [
                x
                for x in report["B1"]
                if x["max_retries"] == k and target in ("all", x["target"])
            ]
            if rows:
                stats[f"{target}_{k}"] = dict(
                    n=len(rows),
                    switch_ms=mean(x["switch_ms"] for x in rows),
                    total_ms=mean(x["total_ms"] for x in rows),
                    success=mean(x["switched"] for x in rows),
                    correct=mean(x["ok"] for x in rows),
                )
    ok = sum(x["passed"] for x in report["B2"])
    report["summary"] = dict(
        B1=stats,
        B2=dict(
            passed=ok,
            executed=len(report["B2"]),
            planned=6,
            rate=ok / 6 if len(report["B2"]) == 6 else None,
        ),
    )
    save()


async def tickets(root):
    from backend import app as api

    db = root / "tickets.sqlite3"
    os.environ.update(SUPPORT_DB=str(db), CLOUD_LLM_BASE_URL="", LOCAL_LLM_BASE_URL="")
    # Preserve real HTTP dependencies, lifespan, retrieval, graph and stdio. Isolate all data paths.
    original = api.INDEX_DIR
    report["index"] = json.loads((original / "ready.json").read_bytes())
    api.INDEX_DIR = Path(shutil.copytree(original, root / "index"))
    api.KNOWLEDGE_DIR = root
    report["B2_method"] = (
        "FastAPI ASGI non-streaming /chat, real lifespan + copied Qdrant index, default manual fallback with both models disabled, real LangGraph checkpoints and MCP stdio in temporary SQLite."
    )

    def rows():
        if not db.exists():
            return []
        with closing(sqlite3.connect(db)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(x) for x in conn.execute("select * from tickets order by id")]

    def check(n, name, condition, **evidence):
        report["B2"].append(
            dict(case=n, name=name, passed=bool(condition), db_rows=rows(), **evidence)
        )
        save()
        print(n, name, condition, flush=True)

    async with (
        api.lifespan(api.app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app), base_url="http://in-process"
        ) as client,
    ):
        a, b = [
            (await client.post("/sessions")).raise_for_status().json() for _ in range(2)
        ]

        async def send(user, msg, draft=None, owner=None):
            response = await client.post(
                "/sessions/" + user["thread"] + "/chat",
                json={"message": msg, "draft": draft},
                headers={"Authorization": "Bearer " + (owner or user)["token"]},
            )
            report["http"].append(
                dict(
                    thread=user["thread"],
                    owner=(owner or user)["thread"],
                    message=msg,
                    draft=draft,
                    status=response.status_code,
                    body=response.json(),
                )
            )
            save()
            return response

        async def state():
            return await api.app.state.agent.aget_state(
                {"configurable": {"thread_id": a["thread"]}}
            )

        issue = "OBS 分享链接返回 403 AccessDenied"
        (await send(a, issue)).raise_for_status()

        async def draft():
            d = (await send(a, "创建工单")).raise_for_status().json()["draft"]
            if not d:
                raise RuntimeError("No draft")
            return d

        old = await draft()
        snap = await state()
        check(
            1,
            "interrupt",
            any(t.interrupts for t in snap.tasks)
            and snap.values["request_id"] == old
            and not rows(),
            pending=old,
        )
        cancel = await send(a, "取消", old)
        snap = await state()
        check(
            5,
            "cancel",
            cancel.status_code == 200
            and "已取消" in cancel.text
            and not rows()
            and not snap.values["request_id"]
            and not any(t.interrupts for t in snap.tasks),
        )
        current = await draft()
        snap = await state()
        fields = {k: snap.values[k] for k in ["request_id", "issue", "evidence"]}
        fields["thread"] = a["thread"]
        foreign = await send(a, "确认提交", current, b)
        check(
            4,
            "foreign_token",
            foreign.status_code == 403 and not rows(),
            status=foreign.status_code,
        )
        stale, valid, duplicate = await asyncio.gather(
            *(send(a, "确认提交", x) for x in [old, current, current])
        )
        codes = [valid.status_code, duplicate.status_code]
        stored = rows()
        check(
            3,
            "concurrent_versions",
            old != current
            and stale.status_code == 409
            and sorted(codes) == [200, 409]
            and len(stored) == 1
            and stored[0]["request_id"] == current,
            stale=stale.status_code,
            current=codes,
        )
        read = await send(a, "查询工单")
        record = await asyncio.to_thread(api.call_ticket_mcp, fields, False)
        check(
            6,
            "read_after_write",
            stored == [record]
            and all(record.get(k) == v for k, v in fields.items())
            and read.status_code == 200
            and current in read.text
            and issue in read.text,
            read=record,
        )
        replay = await asyncio.to_thread(api.call_ticket_mcp, fields, True)
        check(
            2,
            "idempotency",
            sorted(codes) == [200, 409]
            and replay == record
            and rows() == stored == [record],
            mcp_replay=replay,
            http=codes,
        )


async def main():
    os.environ.update(
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        LANGCHAIN_TRACING_V2="false",
        LANGSMITH_TRACING="false",
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), Unavailable) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            await routing(server)
        except Exception as e:
            report["errors"]["B1"] = type(e).__name__ + ": " + str(e)[:250]
        finally:
            server.shutdown()
            summarize()
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            await tickets(Path(tmp))
    except Exception as e:
        report["errors"]["B2"] = type(e).__name__ + ": " + str(e)[:250]
        raise
    finally:
        summarize()


if __name__ == "__main__":
    asyncio.run(main())
