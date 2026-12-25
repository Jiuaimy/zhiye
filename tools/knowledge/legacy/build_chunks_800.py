"""
先约定这版切片规则：
- 正文在同一页、同一标题下合并，每段最多 800 个字符。
- 遇到标题，更新后续片段的 heading，标题文字本身也保留。
- 表格独立保存，保留完整 HTML、可检索的文字和图片路径。完整表格可以超过 800 字符。
- 每段保存原 PDF 文件路径、物理页码及对应的 MinerU 块编号。
800 是我们先选的参数，后面根据检索效果调整。
"""
# 知识库入库前的“整理与切片”

import json
from html.parser import HTMLParser
from pathlib import Path

# 读取部分

ROOT = Path(__file__).resolve().parents[3]
TITLE = "对象存储服务 OBS 常见问题"
MAX_CHARS = 800

json_path = (
    ROOT
    / "knowledge"
    / "parsed"
    / TITLE
    / "auto"
    / f"{TITLE}_content_list.json"
)

blocks = json.loads(json_path.read_text(encoding="utf-8"))

chunks = []
heading = ""

# 表格转文字

class TableText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.parts.append("\t")
        elif tag == "tr":
            self.parts.append("\n")


# 保存或合并片段
# 这个函数先检查能否把当前正文接到上一段后面。类型、页码、标题和长度都满足条件时才合并。 否则新建一个片段。
def add_chunk(
    kind,
    text,
    page,
    block_index,
    table_html="",
    table_image="",
):
    if kind == "text" and chunks:
        previous = chunks[-1]
        combined = previous["text"] + "\n\n" + text

        if (
            previous["type"] == "text"
            and previous["page"] == page
            and previous["heading"] == heading
            and len(combined) <= MAX_CHARS
        ):
            previous["text"] = combined
            previous["block_indices"].append(block_index)
            return

    chunks.append({
        "chunk_id": f"obs-faq-{len(chunks) + 1:05d}",
        "title": TITLE,
        "source_pdf": f"knowledge/raw/{TITLE}.pdf",
        "heading": heading,
        "page": page,
        "type": kind,
        "text": text,
        "table_html": table_html,
        "table_image": table_image,
        "needs_review": kind == "table" and not table_html.strip(),
        "block_indices": [block_index],
    })


# 遍历 MinerU 内容块
for block_index, block in enumerate(blocks):
    page = block["page_idx"] + 1

    if block["type"] == "text":
        text = block.get("text", "").strip()

        if not text:
            continue

        if block.get("text_level"):
            heading = text

        for start in range(0, len(text), MAX_CHARS):
            piece = text[start:start + MAX_CHARS]
            add_chunk("text", piece, page, block_index)

    elif block["type"] == "table":
        table_html = block.get("table_body", "")

        parser = TableText()
        parser.feed(table_html)
        parser.close()

        lines = (
            block.get("table_caption", [])
            + ["".join(parser.parts).strip()]
            + block.get("table_footnote", [])
        )
        text = "\n".join(line for line in lines if line.strip())

        image = block.get("img_path", "")
        if image:
            image = (
                (json_path.parent / image)
                .relative_to(ROOT)
                .as_posix()
            )

        add_chunk(
            "table",
            text,
            page,
            block_index,
            table_html,
            image,
        )

output_path = ROOT / "knowledge" / "archive" / "chunks_800.json"
output_path.write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

table_count = sum(chunk["type"] == "table" for chunk in chunks)
review_count = sum(chunk["needs_review"] for chunk in chunks)

print(f"原始内容块：{len(blocks)}")
print(f"检索片段：{len(chunks)}")
print(f"表格片段：{table_count}")
print(f"待检查表格：{review_count}")
print(f"保存位置：{output_path}")