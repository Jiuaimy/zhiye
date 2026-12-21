import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = ROOT / "data" / "knowledge"
SAMPLE_DIR = KNOWLEDGE_DIR / "samples"
TECH_DIR = KNOWLEDGE_DIR / "tidb-8.5"
MANUAL_DIR = KNOWLEDGE_DIR / "device-manuals"
OBS_DIR = KNOWLEDGE_DIR / "obs"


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


def load_cached_pages(path: Path) -> list[tuple[str, str]] | None:
    cache = path.with_suffix(".pages.json")
    if not cache.is_file():
        return None
    record = json.loads(cache.read_text(encoding="utf-8"))
    stat = path.stat()
    if record["size"] != stat.st_size or record["mtime_ns"] != stat.st_mtime_ns:
        return None
    return [(heading, text) for heading, text in record["pages"]]


def load_pdf_topics(path: Path, page_sections: list[tuple[str, str]]) -> dict[str, str]:
    outline = path.with_suffix(".outline.json")
    if not outline.is_file():
        return {}
    record = json.loads(outline.read_text(encoding="utf-8"))
    stat = path.stat()
    if record["size"] != stat.st_size or record["mtime_ns"] != stat.st_mtime_ns:
        return {}

    starts: dict[int, list[str]] = {}
    for _, title, page in record["entries"]:
        label = re.sub(r"^\d+(?:\.\d+)*\s+", "", title).strip()
        if page > 0 and label and re.sub(r"\s+", "", label) != "目录":
            starts.setdefault(page, []).append(label)
    active = ""
    topics = {}
    for page, (section, _) in enumerate(page_sections, 1):
        if page in starts:
            headings = list(dict.fromkeys(starts[page]))
            topics[section] = " · ".join(headings)[:180]
            active = headings[-1]
        elif active:
            topics[section] = active
    return topics


def cache_obs_outlines() -> None:
    from pypdf import PdfReader

    def bookmarks(reader, items, depth=1):
        for item in items:
            if isinstance(item, list):
                yield from bookmarks(reader, item, depth + 1)
                continue
            page = reader.get_destination_page_number(item)
            if page is not None and page >= 0:
                yield depth, item.title, page + 1

    for path in sorted(OBS_DIR.glob("*.pdf")):
        stat = path.stat()
        with path.open("rb") as source:
            reader = PdfReader(source)
            entries = list(bookmarks(reader, reader.outline))
        record = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "entries": entries}
        cache = path.with_suffix(".outline.json")
        temporary = cache.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(cache)
        print(f"{path.name}: {len(entries)} bookmarks", flush=True)


if __name__ == "__main__":
    cache_obs_outlines()
