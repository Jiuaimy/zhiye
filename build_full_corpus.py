"""分层解析全量建片脚本：
- 《对象存储服务 OBS 常见问题.pdf》沿用本练习已核对的 MinerU 2.7.6 产出（231 片段）；
- 其余 26 份 OBS PDF 与 4 份 Markdown 复用原仓逐页缓存与大纲，统一走 320/150 词法单元切分。
输出写入 knowledge/chunks_full.json，不覆盖单本 chunks_reviewed.json。
"""

import json
import re
from dataclasses import asdict
from pathlib import Path

from backend.config import KNOWLEDGE_DIR, PROJECT_ROOT
from backend.knowledge.chunking import chunk_sections
from backend.knowledge.json_files import write_json

ORIG_OBS_DIR = PROJECT_ROOT.parent / "enterprise-knowledge-rag" / "data" / "knowledge" / "obs"
MINERU_FAQ_CHUNKS = KNOWLEDGE_DIR / "chunks_reviewed.json"
OUT_PATH = KNOWLEDGE_DIR / "chunks_full.json"
FAQ_FILENAME = "对象存储服务 OBS 常见问题.pdf"


def load_markdown(path: Path) -> tuple[str, list[tuple[str, str]]]:
    document = path.read_text(encoding="utf-8-sig").strip()
    title = path.stem
    if document.startswith("---\n"):
        metadata, closing, body = document[4:].partition("\n---\n")
        if closing:
            title_field = re.search(r"^title:[ \t]*(.+)$", metadata, re.MULTILINE)
            if title_field:
                title = title_field.group(1).strip().strip("'\"") or title
            document = body.strip()
    header, *parts = re.split(r"^## ", document, flags=re.MULTILINE)
    first_line, _, rest = header.strip().partition("\n")
    intro = header.strip()
    if first_line.startswith("# "):
        title = first_line[2:].strip()
        intro = rest.strip()
    headings = [("正文", intro)]
    for part in parts:
        heading, _, content = part.partition("\n")
        headings.append((heading.strip(), content.strip()))
    return title, [(heading, content) for heading, content in headings if content]


def load_cached_pages(path: Path) -> list[tuple[str, str]]:
    cache = path.with_suffix(".pages.json")
    if not cache.is_file():
        raise FileNotFoundError(f"缺少逐页缓存：{cache}")
    record = json.loads(cache.read_text(encoding="utf-8"))
    return [(heading, text) for heading, text in record["pages"]]


def load_pdf_topics(path: Path, page_sections: list[tuple[str, str]]) -> dict[str, str]:
    outline = path.with_suffix(".outline.json")
    if not outline.is_file():
        return {}
    record = json.loads(outline.read_text(encoding="utf-8"))
    starts: dict[int, list[str]] = {}
    for _, title, page in record["entries"]:
        label = re.sub(r"^\d+(?:\.\d+)*\s+", "", title).strip()
        if page > 0 and label and re.sub(r"\s+", "", label) != "目录":
            starts.setdefault(page, []).append(label)
    active = ""
    topics: dict[str, str] = {}
    for page, (section, _) in enumerate(page_sections, 1):
        if page in starts:
            headings = list(dict.fromkeys(starts[page]))
            topics[section] = " · ".join(headings)[:180]
            active = headings[-1]
        elif active:
            topics[section] = active
    return topics


def main() -> None:
    if not MINERU_FAQ_CHUNKS.is_file():
        raise FileNotFoundError(f"请先运行 build_chunks.py 生成 MinerU FAQ 片段：{MINERU_FAQ_CHUNKS}")
    if not ORIG_OBS_DIR.is_dir():
        raise FileNotFoundError(f"未找到原 OBS 手册目录：{ORIG_OBS_DIR}")

    # 1. 载入已核对的 MinerU《常见问题》231 片段
    mineru_chunks = json.loads(MINERU_FAQ_CHUNKS.read_text(encoding="utf-8"))
    all_chunks: list[dict] = []
    for c in mineru_chunks:
        item = dict(c)
        item["parser"] = "mineru"
        item["filename"] = FAQ_FILENAME
        all_chunks.append(item)

    # 2. 其余 26 份 OBS PDF 复用 *.pages.json + *.outline.json，按 320 词法单元切分
    pdf_count = 0
    pypdf_chunk_count = 0
    for pdf_path in sorted(ORIG_OBS_DIR.glob("*.pdf")):
        if pdf_path.name == FAQ_FILENAME:
            continue
        page_sections = load_cached_pages(pdf_path)
        topics = load_pdf_topics(pdf_path, page_sections)
        sections = [
            {
                "title": pdf_path.stem,
                "section": heading,
                "url": f"local://obs/{pdf_path.name}",
                "text": text,
                "scope": "obs",
                "kind": "OBS手册",
                "download_url": f"/manual/{pdf_path.name}",
                "topic": topics.get(heading, ""),
            }
            for heading, text in page_sections
            if text.strip()
        ]
        chunks = chunk_sections(sections, max_words=320)
        for idx, chunk in enumerate(chunks, 1):
            row = asdict(chunk)
            if not row["text"].strip():
                continue
            row["chunk_id"] = f"{pdf_path.stem}-{idx:05d}"
            row["parser"] = "pypdf"
            row["filename"] = pdf_path.name
            all_chunks.append(row)
            pypdf_chunk_count += 1
        pdf_count += 1

    # 3. 4 份 Markdown SDK 说明，按 150 词法单元切分
    md_count = 0
    md_chunk_count = 0
    for md_path in sorted(ORIG_OBS_DIR.glob("*.md")):
        title, headings = load_markdown(md_path)
        sections = [
            {
                "title": title,
                "section": heading,
                "url": f"local://obs/{md_path.name}",
                "text": content,
                "scope": "obs",
                "kind": "OBS文档",
                "download_url": None,
                "topic": heading,
            }
            for heading, content in headings
            if content.strip()
        ]
        chunks = chunk_sections(sections, max_words=150)
        for idx, chunk in enumerate(chunks, 1):
            row = asdict(chunk)
            if not row["text"].strip():
                continue
            row["chunk_id"] = f"{md_path.stem}-{idx:05d}"
            row["parser"] = "markdown"
            row["filename"] = md_path.name
            all_chunks.append(row)
            md_chunk_count += 1
        md_count += 1

    write_json(OUT_PATH, all_chunks)
    print(f"分层全量语料生成完成：{OUT_PATH}")
    print(f"  - MinerU PDF (1本):  {len(mineru_chunks)} 片段")
    print(f"  - pypdf PDF ({pdf_count}本): {pypdf_chunk_count} 片段")
    print(f"  - Markdown ({md_count}份):  {md_chunk_count} 片段")
    print(f"  - 总计:              {len(all_chunks)} 片段")


if __name__ == "__main__":
    main()
