"""Evaluate retrieval through the local FastAPI endpoint without calling the LLM."""

import argparse
import csv
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re
from statistics import mean
import sys
from time import perf_counter
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
CUTOFFS = (1, 3, 5)
TARGET = 0.90


def normalize(text):
    return re.sub(r"\s+", "", text).casefold()


def filename(source):
    return unquote(urlsplit(source["download_url"] or source["url"]).path.rsplit("/", 1)[-1])


def is_evidence(case, source):
    return evidence_matches(case, filename(source), source["section"], normalize(source["text"]))


def evidence_matches(case, file, section, text):
    return (
        fnmatchcase(file, case["file"])
        and (not case["section"] or section == case["section"])
        and all(normalize(anchor) in text for anchor in case["anchors"].split("|"))
    )


def load_cases():
    with (HERE / "equivalent-evidence.tsv").open(encoding="utf-8-sig", newline="") as file:
        alternatives = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    with (HERE / "retrieval.tsv").open(encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file, delimiter="\t"))
    for case in cases:
        case["alternatives"] = [label for label in alternatives if label["id"] == case["id"]]
    return cases


def load_obs_cases():
    with (HERE / "obs-retrieval.tsv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))
    cases = []
    for row in rows:
        labels = [
            {"file": "对象存储服务 OBS *.pdf", "section": "", "anchors": anchors.strip()}
            for anchors in row["evidence"].split("||")
        ]
        cases.append({**row, "scope": "obs", **labels[0], "alternatives": labels[1:]})
    return cases


def audit(cases):
    sys.path.insert(0, str(HERE.parent))
    from app import local_chunks

    sources = [(chunk.scope, filename(vars(chunk)), chunk.section, normalize(chunk.text)) for chunk in local_chunks]
    missing = [
        f"{case['id']} ({label['anchors']})"
        for case in cases
        for label in (case, *case["alternatives"])
        if not any(scope == case["scope"] and evidence_matches(label, file, section, body)
                   for scope, file, section, body in sources)
    ]
    if missing:
        raise SystemExit(f"Gold evidence missing from the indexed chunks: {', '.join(missing)}")
    print(f"Verified gold evidence for {len(cases)} cases.")


def run(base_url, case, method, scope_mode):
    scope = case["scope"] if scope_mode == "selected" else "all"
    payload = {
        "scope": scope, "question": case["question"], "retrieval": method, "top_k": 5, "generate": False,
    }
    request = Request(
        f"{base_url.rstrip('/')}/api/ask",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = perf_counter()
    with urlopen(request, timeout=120) as response:
        sources = json.load(response)["sources"]
    elapsed = round((perf_counter() - start) * 1000)
    strict_rank = next((rank for rank, source in enumerate(sources, 1) if is_evidence(case, source)), None)
    rank = next((
        rank for rank, source in enumerate(sources, 1)
        if any(is_evidence(label, source) for label in (case, *case["alternatives"]))
    ), None)
    return {
        "id": case["id"], "question": case["question"],
        "category": case.get("category", case["scope"]), "requested_scope": scope,
        "method": method, "gold_rank": rank, "original_gold_rank": strict_rank, "milliseconds": elapsed,
        "returned": [
            {
                "file": filename(source), "section": source["section"], "score": source["score"],
                **({"text": source["text"]} if case["scope"] == "obs" and rank is None else {}),
            }
            for source in sources
        ],
    }


def metrics(rows):
    return {
        "cases": len(rows),
        **{f"recall@{k}": round(mean(0 < (row["gold_rank"] or 0) <= k for row in rows), 6) for k in CUTOFFS},
        "mrr@5": round(mean(1 / row["gold_rank"] if row["gold_rank"] else 0 for row in rows), 6),
        "p50_ms": sorted(row["milliseconds"] for row in rows)[(len(rows) - 1) // 2],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("legacy", "obs"), default="legacy")
    parser.add_argument("--base-url", default="http://127.0.0.1:8782")
    parser.add_argument("--scope", choices=("selected", "all"))
    parser.add_argument("--method", choices=("both", "keyword", "hybrid"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    is_obs = args.dataset == "obs"
    cases = load_obs_cases() if is_obs else load_cases()
    scope_mode = args.scope or ("all" if is_obs else "selected")
    method_option = args.method or ("hybrid" if is_obs else "both")
    output = args.output or HERE / ("obs-current.json" if is_obs else "results.json")
    if args.audit_only:
        audit(cases)
        return 0

    library_url = f"{args.base_url.rstrip('/')}/api/library"
    with urlopen(library_url, timeout=30) as response:
        library = json.load(response)

    methods = ("keyword", "hybrid") if method_option == "both" else (method_option,)
    all_rows = []
    summary = {}
    for method in methods:
        rows = []
        for case in cases:
            row = run(args.base_url, case, method, scope_mode)
            rows.append(row)
            print(f"{method:7} {case['id']}: rank={row['gold_rank']} ({row['milliseconds']} ms)", flush=True)
        all_rows.extend(rows)
        categories = sorted({row["category"] for row in rows})
        summary[method] = {
            "overall": metrics(rows),
            "original_labels": metrics([dict(row, gold_rank=row["original_gold_rank"]) for row in rows]),
            "by_category": {
                category: metrics([row for row in rows if row["category"] == category])
                for category in categories
            },
        }

    report = {
        "dataset": args.dataset, "scope": scope_mode, "target_recall@5": TARGET,
        "threshold_inclusive": not is_obs,
        "library": {"documents": len(library["documents"]), "chunks": library["chunks"]},
        "summary": summary, "rows": all_rows,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for method, scores in summary.items():
        print(method, scores["overall"])
    if "hybrid" not in summary:
        return 0
    recall = summary["hybrid"]["overall"]["recall@5"]
    return int(recall <= TARGET if is_obs else recall < TARGET)


if __name__ == "__main__":
    raise SystemExit(main())
