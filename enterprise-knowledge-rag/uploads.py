import hashlib
import json
import re
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from knowledge import ROOT


UPLOAD_DIR = ROOT / "data" / "uploads"
MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 300_000
SUPPORTED = {".txt", ".md", ".docx", ".pdf"}


def original_path(document_id: str, name: str) -> Path:
    return UPLOAD_DIR / f"{document_id}{Path(name).suffix.lower()}"


def document_file(document: dict) -> Path:
    return original_path(document.get("blob_id", document["id"]), document["title"])


def read_upload(document_id: str) -> dict | None:
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        return None
    path = UPLOAD_DIR / f"{document_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def iter_uploads() -> Iterator[dict]:
    for path in sorted(UPLOAD_DIR.glob("*.json")):
        yield json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(suffix=".tmp", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            temporary.replace(path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def extract_sections(name: str, data: bytes, *, max_pdf_pages: int | None = 150) -> list[tuple[str, str]]:
    suffix = Path(name).suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = data.decode(encoding)
        except UnicodeDecodeError:
            text = data.decode("gb18030")
        if "\x00" in text:
            raise ValueError("无法将此文件识别为文本。")
        return [("正文", text)]

    if suffix == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise ValueError("无法读取 PDF，请检查文件格式。")
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("请先解密 PDF 再上传。")
        if max_pdf_pages is not None and len(reader.pages) > max_pdf_pages:
            raise ValueError(f"PDF 最多支持 {max_pdf_pages} 页。")
        return [(f"第 {number} 页", page.extract_text()) for number, page in enumerate(reader.pages, 1)]

    with ZipFile(BytesIO(data)) as package:
        if sum(member.file_size for member in package.infolist()) > 50 * 1024 * 1024:
            raise ValueError("Word 文档解包后的体积过大。")
    paragraphs = []
    for block in Document(BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            paragraphs.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            paragraphs.append(block.text)
    return [("正文", "\n\n".join(paragraphs))]


def save_upload(name: str, data: bytes, *, prepare: Callable[[dict], None], replace_id: str | None = None) -> dict:
    if Path(name).suffix.lower() not in SUPPORTED:
        raise ValueError("支持 TXT、Markdown、DOCX 和 PDF 文件。")
    if len(data) > MAX_BYTES:
        raise ValueError("文件大小不能超过 10 MB。")

    digest = hashlib.sha256(name.encode("utf-8") + b"\0" + data).hexdigest()
    document_id = replace_id or digest
    existing = read_upload(document_id)
    if replace_id is None and (existing is None or existing.get("blob_id", existing["id"]) != digest):
        match = next((item for item in iter_uploads() if item.get("blob_id", item["id"]) == digest), None)
        if match:
            existing = match
            document_id = match["id"]
    if existing and existing.get("blob_id", document_id) == digest:
        prepare(existing)
        original = document_file(existing)
        if not original.is_file():
            atomic_write(original, data)
        return existing
    if existing and replace_id is None:
        document_id = token_hex(32)
    try:
        extracted = extract_sections(name, data)
    except (UnicodeError, BadZipFile, PackageNotFoundError, XMLSyntaxError, PyPdfError, KeyError) as error:
        raise ValueError("文件格式损坏或文本编码无法识别。") from error
    if sum(len(text) for _, text in extracted) > MAX_TEXT:
        raise ValueError("提取的文本超过 30 万字符，请拆分后上传。")

    url = f"/api/documents/{document_id}/text"
    sections = [
        {"title": name, "section": section, "url": url, "text": text.strip(),
         "scope": "upload", "kind": "本地上传"}
        for section, text in extracted if text.strip()
    ]
    if not sections:
        raise ValueError("未找到可提取的文本。扫描件需先进行 OCR。")

    document = {"id": document_id, "blob_id": digest, "title": name, "url": url, "sections": sections}
    prepare(document)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(document_file(document), data)
    atomic_write(UPLOAD_DIR / f"{document_id}.json", json.dumps(document, ensure_ascii=False).encode("utf-8"))
    return document


def uploaded_sections() -> list[dict]:
    sections = []
    for document in iter_uploads():
        document_id = document["id"]
        if document_file(document).is_file():
            download_url = f"/api/documents/{document_id}/file"
            sections.extend({**section, "download_url": download_url} for section in document["sections"])
        else:
            sections.extend(document["sections"])
    return sections
