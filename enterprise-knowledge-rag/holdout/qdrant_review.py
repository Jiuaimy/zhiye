"""Summarize per-response semantic judgments against the recorded actor outputs."""
import argparse
import csv
import json
from pathlib import Path

from audit import cases, sha
from qdrant100 import OUT, read, summarize, verify_frozen


def review(mode):
    path=OUT/f"{mode}.jsonl"
    raw=read(path)
    metrics, _ = summarize(raw)
    marks=(OUT/f"{mode}-semantic.txt").read_text(encoding="utf-8-sig").split()
    assert len(marks)==len(raw)==100 and set(marks)<={"S","N","U"}
    with (OUT/f"{mode}-semantic.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["id","code","question","answer"])
        for row,mark,record in zip(cases(),marks,raw,strict=True):
            assert row["id"]==record["id"]
            writer.writerow([row["id"],mark,row["question"],record["answer"]])
    return dict(supported=sum(m=="S" for m in marks),
                insufficient=sum(m=="N" for m in marks),unsupported=sum(m=="U" for m in marks),
                raw_hash=sha(path), **metrics)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("modes",nargs="+",choices=["before","after"])
    args=parser.parse_args()
    verify_frozen()
    report={mode:review(mode) for mode in args.modes}
    output=json.dumps(report,ensure_ascii=False,indent=2)
    (OUT/"semantic-summary.json").write_text(output,encoding="utf8")
    print(output)
