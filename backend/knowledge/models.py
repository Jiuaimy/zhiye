"""沿用 enterprise-knowledge-rag/rag.py 的 Chunk。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    title: str
    section: str
    url: str
    text: str
    scope: str = "upload"
    kind: str = "本地文件"
    download_url: str | None = None
    topic: str = ""
