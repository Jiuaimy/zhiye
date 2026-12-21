"""Combine the fixed semantic rubric and measured first-hop rankings."""
from score import read, out, json, csv, Counter, statistics, aggregate

rows=list(read())
with (out/"review.csv").open(encoding="utf-8-sig") as f:
    notes=list(csv.DictReader(f))
ranks=json.loads((out/"retriever.json").read_text())["ranks"]
assert len(rows)==len(notes)==len(ranks)==100
for row,note in zip(rows,notes,strict=True):
    assert row["id"]==note["id"]
    row["code"]=note["code"]
    row["kb"]=ranks[row["id"]]
    row["stage"]=note["stage"] if row["calls"] else "未检索"
    if row["calls"]:
        assert row["kb"]==row["rank"]

def report(group):
    n=len(group)
    return dict(n=n, kb_hits=sum(bool(r["kb"]) for r in group),
                kb_mrr=round(sum(1/r["kb"] if r["kb"] else 0 for r in group)/n,5),
                first_hits=sum(bool(r["rank"]) for r in group),
                supported=sum(r["code"]=="S" for r in group),
                median_ms=statistics.median(r["ms"] for r in group))

data=dict(groups={g:report([r for r in rows if r["group"]==g]) for g in dict.fromkeys(r["group"] for r in rows)},
          failures={stage:[r["id"] for r in rows if r["stage"]==stage and r["code"]!="S"]
                    for stage in dict.fromkeys(r["stage"] for r in rows)},
          missing_search={r["id"]:r["kb"] for r in rows if not r["calls"]},
          missed_by_kb=[r["id"] for r in rows if not r["kb"]],
          search_requests=aggregate([r for r in rows if r["calls"]]))
(out/"diagnosis.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
for name,group in data["groups"].items():
    print("|",name,"|"," | ".join(map(str,group.values())),"|")
for k,v in data.items():
    if k!="groups":print(k,v)
