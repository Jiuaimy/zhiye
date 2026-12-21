"""Exercise production citation formatting with recorded search results, no new model calls."""
import asyncio
import os
import re
import sys
from unittest.mock import patch

from score import read, out, json, src, hit, sha

sys.path.insert(0, str(src / "agents"))
import support_agent

async def main():
    os.environ["SUPPORT_RETRIEVAL"] = "hybrid"
    rows = list(read())
    turns = [json.loads(x) for x in (out/"turns.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == len(turns) == 100
    results = []
    for row, turn in zip(rows, turns, strict=True):
        calls = iter(turn["calls"])
        async def recorded(client, query, method):
            call = next(calls)
            assert method == call["method"]
            return [dict(s, section=s["page"]) for s in call["sources"]]

        quotes = []
        if turn["calls"]:
            with patch.object(support_agent, "search_manual", recorded):
                content, _ = await support_agent.retrieve(row["question"])
            assert not list(calls)
            quotes = re.findall(r"^> (.+)$", content, re.M)
            assert quotes == row["replay"], row["id"]
        results.append(dict(id=row["id"], before=row["visible"],
                            after=any(hit(row,q) for q in quotes), quotes=quotes))
    data = dict(baseline=sha(out/"turns.jsonl"), formatter=sha(src/"support_excerpt.py"),
                before=sum(r["before"] for r in results), after=sum(r["after"] for r in results),
                cases=results)
    (out/"replay.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),encoding="utf8")
    print(data["before"], data["after"])

if __name__ == "__main__":
    asyncio.run(main())
