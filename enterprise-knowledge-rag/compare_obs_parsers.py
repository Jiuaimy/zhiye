"""Compare PDF parsers on the same original OBS pages, entirely offline at inference time."""
import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from pypdf import PdfReader, PdfWriter
from knowledge import OBS_DIR, ROOT

SAMPLE = {
    # Read physical PDF pages. Keep this selection fixed for both parsers.
    "faq": ("对象存储服务 OBS 常见问题.pdf", (10, 34, 67)),
    "access": ("对象存储服务 OBS 权限配置指南.pdf", (8, 38, 91)),
    "sdk": ("对象存储服务 OBS Python.pdf", (11, 26, 33)),
}
OUTPUT = ROOT.parent / "验收结果" / "obs-qdrant" / "parsers"


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")


def prepare():
    items = OUTPUT/"input"
    items.mkdir(parents=True,exist_ok=True)
    baseline = {}
    for slug,(name,pages) in SAMPLE.items():
        path=OBS_DIR/name
        original_hash=sha256(path.read_bytes()).hexdigest()
        reader=PdfReader(path)
        subset=PdfWriter()
        start=time.perf_counter()
        contents=[reader.pages[p-1].extract_text() for p in pages]
        elapsed=time.perf_counter()-start
        for p in pages:
            subset.add_page(reader.pages[p-1])
        with (items/f"{slug}.pdf").open("wb") as out:
            subset.write(out)
        baseline[slug]=dict(document=name,sha256=original_hash,original_pages=list(pages),
                            text=contents,extract_seconds=elapsed)
    write(OUTPUT/"pypdf.json",baseline)


def compact(text):
    return re.sub(r"\s+","",text)


def compare():
    entries=json.loads((OUTPUT/"pypdf.json").read_text(encoding="utf8"))
    rows=[]
    for slug,meta in entries.items():
        files=list((OUTPUT/"mineru"/slug).rglob("*_content_list.json"))
        if not files: raise FileNotFoundError(slug)
        if len(files)!=1: raise ValueError(files)
        blocks=defaultdict(list)
        for item in json.loads(files[0].read_text(encoding="utf8")):
            pos=item["page_idx"]
            if not 0<=pos<len(meta["original_pages"]): raise ValueError(item)
            blocks[pos].append(item)
        for i,page in enumerate(meta["original_pages"]):
            raw=blocks[i]
            mineru=" ".join(block.get("text","") for block in raw)
            before=compact(meta["text"][i])
            after=compact(mineru)
            rows.append(dict(document=meta["document"],original_page=page,
                             pypdf_characters=len(before),mineru_text_characters=len(after),
                             text_sequence_similarity=round(SequenceMatcher(None,before,after,autojunk=False).ratio(),3),
                             tables=sum(b.get("type")=="table" for b in raw),
                             images=sum(b.get("type")=="image" for b in raw),
                             structured_blocks=len(raw)))
    write(OUTPUT/"comparison.json",rows)
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("step",choices=["prepare","compare"])
    {"prepare":prepare,"compare":compare}[arg.parse_args().step]()
