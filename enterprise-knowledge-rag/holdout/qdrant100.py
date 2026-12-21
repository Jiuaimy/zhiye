"""Same frozen OBS questions through independent local gateways, with paired metrics."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import statistics
import sys
import tempfile
import threading
import time
from math import ceil

import httpx
import uvicorn

from audit import HERE, ROOT, cases, sha, hit, normalize

OUT=ROOT.parent/"验收结果"/"obs-qdrant"
TOOLKIT=ROOT.parent/"agent-service-toolkit"/"src"
QUOTE=re.compile(r"^\[(.+?) · (.+?)\]\(([^)\n]+)\)\n\n> (.+)$",re.M)


def verify_frozen():
    record=json.loads((HERE/"frozen.json").read_text(encoding="utf8"))
    assert len(cases()) == 100
    for name,digest in record["hashes"].items():
        if sha(ROOT/name)!=digest: raise ValueError(name)


def compact(sources):
    return [dict(title=s["title"],page=s["section"],text=s["text"],
                 url=s.get("download_url")) for s in sources]


def rank(row,sources):
    return next((i for i,s in enumerate(sources,1) if hit(row,s["text"])),None)


def run(name, url):
    sys.path.insert(0,str(TOOLKIT))
    os.environ.update(KNOWLEDGE_URL=url,LANGSMITH_TRACING="false",
                      SUPPORT_RETRIEVAL="hybrid",LLM_BASE_URL="http://127.0.0.1:8785/v1",
                      LLM_MODEL="obs-qwen",LLM_API_KEY="",LLM_RESPONSE_FORMAT="json_schema")
    import support_api, support_agent
    calls=[]
    search=support_agent.search_manual
    async def capture(client,query,method):
        sources=await search(client,query,method)
        calls.append(dict(method=method,sources=compact(sources)))
        return sources
    support_agent.search_manual=capture
    path=OUT/f"{name}.jsonl"
    provenance=dict(knowledge_url=url,questions_sha=sha(HERE/"questions.txt"),
        files={p.name:sha(p) for p in [TOOLKIT/"support_api.py",TOOLKIT/"support_router.py",
                                       TOOLKIT/"agents/support_agent.py",TOOLKIT/"support_excerpt.py",
                                       HERE/"frozen.json",Path(__file__)]})
    mp=OUT/f"{name}-manifest.json"
    if mp.exists():
        assert provenance==json.loads(mp.read_text(encoding="utf8"))
    else:
        mp.write_text(json.dumps(provenance,indent=2),encoding="utf8")
    data=cases()
    done=read(path) if path.exists() else []
    assert [r["id"] for r in done]==[r["id"] for r in data[:len(done)]]
    with tempfile.TemporaryDirectory() as home,socket.socket() as sock:
        os.environ["SUPPORT_HOME"]=home
        sock.bind(("127.0.0.1",0))
        base=f"http://127.0.0.1:{sock.getsockname()[1]}"
        server=uvicorn.Server(uvicorn.Config(support_api.app,log_level="error"))
        worker=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        worker.start()
        try:
            for _ in range(160):
                if server.started: break
                if not worker.is_alive(): raise RuntimeError("Gateway stopped")
                time.sleep(.05)
            else:
                raise RuntimeError("Gateway startup timeout")
            with httpx.Client(base_url=base,trust_env=False,timeout=190) as client, \
                 path.open("a",encoding="utf8") as stream:
                for row in data[len(done):]:
                    auth=client.post("/sessions").raise_for_status().json()
                    calls.clear()
                    start=time.perf_counter()
                    response=client.post("/sessions/"+auth["thread"]+"/chat",
                        json={"message":row["question"]},
                        headers={"Authorization":"Bearer "+auth["token"]}).raise_for_status()
                    result=response.json()
                    ms=round(1000*(time.perf_counter()-start))
                    actual=calls[0]["sources"] if calls else []
                    if calls and any(c["method"]!="hybrid" for c in calls):
                        raise RuntimeError(f"Hybrid fallback on {row['id']}")
                    if not calls and result["trace"]["tool"]=="search_manual":
                        raise RuntimeError(f"Search unavailable on {row['id']}")
                    supplemental=[]
                    if not calls:
                        kb=client.post(url+"/api/ask",json=dict(scope="obs",top_k=5,generate=False,
                                                retrieval="hybrid",question=row["question"]))
                        supplemental=compact(kb.raise_for_status().json()["sources"])
                    record=dict(id=row["id"],ms=ms,trace=result["trace"],answer=result["content"],
                                rank=rank(row,actual),retriever_rank=rank(row,actual or supplemental),
                                calls=calls,supplemental=supplemental)
                    stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                    stream.flush()
                    print(row["id"], record["rank"], ms, flush=True)
        finally:
            server.should_exit=True
            worker.join(10)
    verify_frozen()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def cached_page(files,title,page):
    if title not in files:
        source=ROOT/"data"/"knowledge"/"obs"/(title+".pages.json")
        files[title]=dict(json.loads(source.read_text(encoding="utf8"))["pages"]) if source.exists() else {}
    return files[title].get(page,"")


def summarize(records):
    data=cases()
    assert len(records)==len(data)==100
    counts=dict(quote_total=0,valid_pdf_quotes=0,visible_anchor_questions=0)
    pages={}
    failures=[]
    reviews=[]
    for row,record in zip(data,records,strict=True):
        assert row["id"]==record["id"]
        quotes=QUOTE.findall(record["answer"])
        visible=[]
        for title,page,url,quote in quotes:
            original=normalize(cached_page(pages,title,page))
            counts["quote_total"]+=1
            if original and normalize(quote.strip("…")) in original and url.endswith("#page="+page.split()[1]):
                counts["valid_pdf_quotes"]+=1
                visible.append(quote)
        anchors=any(hit(row,q) for q in visible)
        counts["visible_anchor_questions"]+=anchors
        if not record["rank"]:failures.append(row["id"])
        reviews.append(dict(id=row["id"],question=row["question"],anchors=row["anchors"],
                            retrieved=record["rank"],visible_anchor=anchors,quotes=quotes,
                            answer=record["answer"]))
    times=sorted(r["ms"] for r in records)
    return dict(
        retrieval_recall5=sum(bool(r["retriever_rank"]) for r in records)/100,
        gateway_recall5=sum(bool(r["rank"]) for r in records)/100,
        mrr5=round(sum(1/r["rank"] for r in records if r["rank"])/100,6),
        p50_ms=statistics.median(times), p95_ms=times[ceil(.95*len(times))-1],
        **counts, failures=failures), reviews


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("mode",choices=["before","after","score"])
    arg.add_argument("--url")
    args=arg.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    verify_frozen()
    if args.mode!="score":
        if not args.url:arg.error("--url required")
        run(args.mode,args.url)
    else:
        report={}
        for mode in ("before","after"):
            report[mode],rows=summarize(read(OUT/f"{mode}.jsonl"))
            (OUT/f"{mode}-review.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
        (OUT/"paired.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
        print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
