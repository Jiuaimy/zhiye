# 按顺序扫描表格。遇到有 HTML 的表格，记录为一个候选主表。后续空表格先挂到它下面，生成预览供你确认。

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
chunks_path = ROOT / "knowledge" / "archive" / "chunks_800.json"
chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

groups = []
current = None

for chunk in chunks:
    if chunk["type"] != "table":
        continue

    if chunk["table_html"].strip():
        current = {
            "parent": chunk,
            "continuations": [],
        }
        groups.append(current)

    elif chunk["needs_review"]:
        if current is None:
            raise ValueError("发现没有前置表格的空块，需要单独检查")

        current["continuations"].append(chunk)

review_groups = [
    group for group in groups
    if group["continuations"]
]

parts = [
    "<!doctype html>",
    '<html lang="zh-CN">',
    '<meta charset="utf-8">',
    "<title>跨页表格检查</title>",
    """
    <style>
        body {
            max-width: 1200px;
            margin: 32px auto;
            padding: 0 20px;
            font-family: sans-serif;
            line-height: 1.6;
        }
        section {
            margin-bottom: 64px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
        }
        td, th {
            border: 1px solid #aaa;
            padding: 8px;
            vertical-align: top;
        }
    </style>
    """,
    "<h1>跨页表格检查</h1>",
]

for group in review_groups:
    parent = group["parent"]
    continuations = group["continuations"]

    pages = [parent["page"]]
    pages.extend(chunk["page"] for chunk in continuations)

    ids = [parent["chunk_id"]]
    ids.extend(chunk["chunk_id"] for chunk in continuations)

    parts.append("<section>")
    parts.append(f"<h2>{escape(parent['heading'])}</h2>")
    parts.append(f"<p>物理页码：{pages}</p>")
    parts.append(f"<p>片段编号：{escape(', '.join(ids))}</p>")

    pdf_uri = (ROOT / parent["source_pdf"]).as_uri()

    for page in pages:
        link = escape(f"{pdf_uri}#page={page}", quote=True)
        parts.append(
            f'<a href="{link}" target="_blank">'
            f"打开 PDF 第 {page} 页</a> "
        )

    parts.append(parent["table_html"])
    parts.append("</section>")

parts.append("</html>")

output_path = ROOT / "knowledge" / "reports" / "review_tables.html"
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text("\n".join(parts), encoding="utf-8")

print(f"需要对照的跨页表格组数：{len(review_groups)}")
print(f"预览文件：{output_path}")