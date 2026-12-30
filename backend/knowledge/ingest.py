"""MinerU 适配及来源回填，使用 chunk_sections 按词法单元切分。"""

import argparse
from dataclasses import asdict
from html.parser import HTMLParser
import json
import re
from urllib.parse import quote

from backend.config import KNOWLEDGE_DIR, PROJECT_ROOT as ROOT
from .chunking import LEXICAL_UNIT, chunk_sections
from .json_files import write_json

DEFAULT_TITLE = "对象存储服务 OBS 常见问题"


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


def load_table_sources(blocks: list[dict], title: str):
    reviews_path = ROOT / "knowledge" / "table_reviews.json"
    if not reviews_path.exists():
        reviews_path = ROOT / "evaluation" / "table_reviews.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
    source_pdf = f"knowledge/raw/{title}.pdf"

    table_sources = {}
    continuations = set()

    for review in reviews:
        if review["status"] != "confirmed_complete":
            raise ValueError("存在未确认的跨页表格")
        references = [review["parent"]] + review["continuations"]
        indices = []
        for reference in references:
            if len(reference["block_indices"]) != 1:
                raise ValueError("表格检查记录应对应一个原始块")
            index = reference["block_indices"][0]
            block = blocks[index]
            if (
                review["source_pdf"] != source_pdf
                or block["type"] != "table"
                or block["page_idx"] + 1 != reference["page"]
            ):
                raise ValueError("检查记录与原始 MinerU 块不一致")
            indices.append(index)
        table_sources[indices[0]] = {
            "pages": sorted({reference["page"] for reference in references}),
            "block_indices": indices,
        }
        continuations.update(indices[1:])
    return table_sources, continuations


def load_page_parts(blocks, table_sources, continuations, json_path):
    page_parts = {}
    heading = ""

    for index, block in enumerate(blocks):
        if index in continuations:
            continue

        page = block["page_idx"] + 1
        table = None

        if block["type"] == "text":
            text = block.get("text", "").strip()
            if text and block.get("text_level"):
                heading = text

        elif block["type"] == "table":
            html = block.get("table_body", "")
            if not html.strip():
                raise ValueError(f"第{page}页存在未处理的空表格")

            parser = TableText()
            parser.feed(html)
            parser.close()
            lines = (
                block.get("table_caption", [])
                + ["".join(parser.parts)]
                + block.get("table_footnote", [])
            )
            text = "\n".join(line for line in lines if line.strip()).strip()
            table = {
                "block_index": index,
                "html": html,
                "image": block.get("img_path", ""),
            }
        else:
            continue

        if not text:
            continue

        source = table_sources.get(
            index, {"pages": [page], "block_indices": [index]},
        )
        if table is not None:
            table["pages"] = source["pages"]
            if table["image"]:
                table["image"] = (
                    (json_path.parent / table["image"])
                    .relative_to(ROOT)
                    .as_posix()
                )
        page_parts.setdefault(page, []).append({
            "text": "\n\n".join(re.split(r"\n\s*\n", text)),
            "pages": source["pages"],
            "block_indices": source["block_indices"],
            "heading": heading,
            "table": table,
        })
    return page_parts


def split_pages(page_parts: dict, title: str) -> list[dict]:
    source_pdf = f"knowledge/raw/{title}.pdf"
    url = f"/api/knowledge/obs/{quote(title + '.pdf')}"
    results = []

    for page, parts in sorted(page_parts.items()):
        spans = []
        position = 0
        for part in parts:
            start = position
            position += len(part["text"])
            spans.append({**part, "start": start, "end": position})
            position += 2

        page_text = "\n\n".join(part["text"] for part in parts)
        section = {
            "title": title,
            "section": f"第 {page} 页",
            "url": url,
            "download_url": url,
            "scope": "obs",
            "kind": "华为云 OBS 官方文档",
            "text": page_text,
        }

        cursor = 0
        for chunk in chunk_sections([section], max_words=320):
            start = page_text.find(chunk.text, cursor)
            if start < 0:
                raise ValueError("切分结果无法对应原文")
            end = start + len(chunk.text)
            cursor = end
            matched = [
                span for span in spans
                if span["start"] < end and span["end"] > start
            ]

            record = asdict(chunk)
            record.update({
                "chunk_id": f"obs-original-{len(results) + 1:05d}",
                "needs_review": False,
                "merged_into": None,
                "source_pdf": source_pdf,
                "page": page,
                "pages": sorted({p for span in matched for p in span["pages"]}),
                "block_indices": sorted({i for span in matched for i in span["block_indices"]}),
                "headings": list(dict.fromkeys(span["heading"] for span in matched if span["heading"])),
                "tables": [span["table"] for span in matched if span["table"] is not None],
            })
            results.append(record)
    return results


def build_chunks(title: str = DEFAULT_TITLE) -> list[dict]:
    json_path = KNOWLEDGE_DIR / "parsed" / title / "auto" / f"{title}_content_list.json"
    blocks = json.loads(json_path.read_text(encoding="utf-8"))
    table_sources, continuations = load_table_sources(blocks, title)
    page_parts = load_page_parts(blocks, table_sources, continuations, json_path)
    results = split_pages(page_parts, title)

    output_path = KNOWLEDGE_DIR / "chunks_reviewed.json"
    write_json(output_path, results)
    largest = max((len(LEXICAL_UNIT.findall(c["text"])) for c in results), default=0)
    print(f"原始 MinerU 内容块：{len(blocks)}")
    print(f"生成片段：{len(results)}")
    print(f"已复用跨页表格组：{len(table_sources)}")
    print(f"已消解续页占位：{len(continuations)}")
    print(f"片段最大计数单元：{largest}")
    print(f"输出文件：{output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default=DEFAULT_TITLE, help="原始 PDF 文件名，不含扩展名")
    args = parser.parse_args()
    build_chunks(args.title)


if __name__ == "__main__":
    main()

