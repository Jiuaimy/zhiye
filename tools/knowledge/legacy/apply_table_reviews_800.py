# 应用检查记录的脚本

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
knowledge_dir = ROOT / "knowledge"

chunks = json.loads(
    (knowledge_dir / "archive" / "chunks_800.json").read_text(encoding="utf-8")
)
reviews = json.loads(
    (knowledge_dir / "table_reviews.json").read_text(encoding="utf-8")
)

by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

if len(by_id) != len(chunks):
    raise ValueError("chunks.json 中存在重复的片段编号")

for chunk in chunks:
    chunk["pages"] = [chunk["page"]]
    chunk["merged_into"] = None


# 校验和应用逻辑

used_ids = set()


def find_chunk(reference, source_pdf):
    chunk = by_id[reference["chunk_id"]]

    if (
        chunk["source_pdf"] != source_pdf
        or chunk["page"] != reference["page"]
        or chunk["block_indices"] != reference["block_indices"]
        or chunk["type"] != "table"
    ):
        raise ValueError(
            f"片段与检查记录不一致：{reference['chunk_id']}"
        )

    if chunk["chunk_id"] in used_ids:
        raise ValueError(
            f"检查记录重复引用片段：{chunk['chunk_id']}"
        )

    used_ids.add(chunk["chunk_id"])
    return chunk


for review in reviews:
    if review["status"] == "pending":
        continue
    # pending 表示还需要人工检查。continue 让脚本跳过这一组，继续处理下一组。
    if review["status"] != "confirmed_complete":
        raise ValueError("未知的检查状态")

    if not review["continuations"]:
        raise ValueError("检查记录需要列出续页块")

    parent = find_chunk(review["parent"], review["source_pdf"])

    if not parent["table_html"].strip():
        raise ValueError("主表缺少 HTML，请重新核对")

    for reference in review["continuations"]:
        child = find_chunk(reference, review["source_pdf"])

        if (
            child["text"].strip()
            or child["table_html"].strip()
            or child["page"] <= parent["page"]
        ):
            raise ValueError("续页块与空占位条件不符，请重新核对")

        parent["pages"] = sorted(
            set(parent["pages"] + child["pages"])
        )

        child["merged_into"] = parent["chunk_id"]
        child["needs_review"] = False
        child["review_status"] = "merged_continuation"

    parent["needs_review"] = False
    parent["review_status"] = "confirmed_complete"
    parent["review_note"] = review["note"]

# 保存审核后的片段

output_path = knowledge_dir / "archive" / "chunks_800_reviewed.json"
temporary_path = output_path.with_suffix(".tmp")

temporary_path.write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
temporary_path.replace(output_path)

pending_count = sum(chunk["needs_review"] for chunk in chunks)
merged_count = sum(
    chunk["merged_into"] is not None for chunk in chunks
)

print(f"片段记录：{len(chunks)}")
print(f"已处理续页占位：{merged_count}")
print(f"待检查续页块：{pending_count}")
print(f"输出位置：{output_path}")