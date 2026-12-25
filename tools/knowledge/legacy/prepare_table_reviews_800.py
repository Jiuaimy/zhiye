# 批量生成剩余记录

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
knowledge_dir = ROOT / "knowledge"
reviews_path = knowledge_dir / "table_reviews.json"

chunks = json.loads(
    (knowledge_dir / "archive" / "chunks_800.json").read_text(encoding="utf-8")
)
reviews = json.loads(reviews_path.read_text(encoding="utf-8"))


def reference(chunk):
    return {
        "chunk_id": chunk["chunk_id"],
        "page": chunk["page"],
        "block_indices": chunk["block_indices"],
    }


known_parents = {
    review["parent"]["chunk_id"]
    for review in reviews
}

groups = []
current = None

for chunk in chunks:
    if chunk["type"] != "table":
        continue

    if chunk["table_html"].strip():
        current = {
            "source_pdf": chunk["source_pdf"],
            "status": "pending",
            "parent": reference(chunk),
            "continuations": [],
            "note": "",
        }
        groups.append(current)

    elif chunk["needs_review"]:
        if current is None:
            raise ValueError("发现没有主表候选的续页块，需要单独核对")

        current["continuations"].append(reference(chunk))

added = 0

for group in groups:
    parent_id = group["parent"]["chunk_id"]

    if group["continuations"] and parent_id not in known_parents:
        reviews.append(group)
        known_parents.add(parent_id)
        added += 1

temporary_path = reviews_path.with_suffix(".tmp")
temporary_path.write_text(
    json.dumps(reviews, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
temporary_path.replace(reviews_path)

print(f"本次新增待检查组数：{added}")
print(f"检查记录总数：{len(reviews)}")