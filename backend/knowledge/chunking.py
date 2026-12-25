"""原切分算法来自 enterprise-knowledge-rag/rag.py:chunk_sections。"""

import re

from .models import Chunk

LEXICAL_UNIT = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+")


def chunk_sections(sections: list[dict], max_words: int = 150) -> list[Chunk]:
    chunks = []
    for section in sections:
        metadata = {key: section[key] for key in ("title", "section", "url")}
        metadata.update({key: section[key] for key in ("scope", "kind", "download_url", "topic") if key in section})
        paragraphs = []
        word_count = 0
        for paragraph in re.split(r"\n\s*\n", section["text"]):
            units = list(LEXICAL_UNIT.finditer(paragraph))
            if len(units) > max_words:
                if paragraphs:
                    chunks.append(Chunk(**metadata, text="\n\n".join(paragraphs)))
                    paragraphs, word_count = [], 0
                starts = [0, *(unit.start() for unit in units[max_words::max_words]), len(paragraph)]
                for start, end in zip(starts, starts[1:]):
                    chunks.append(Chunk(**metadata, text=paragraph[start:end].strip()))
                continue
            size = len(units)
            if paragraphs and word_count + size > max_words:
                chunks.append(Chunk(**metadata, text="\n\n".join(paragraphs)))
                paragraphs, word_count = [], 0
            paragraphs.append(paragraph)
            word_count += size
        if paragraphs:
            chunks.append(Chunk(**metadata, text="\n\n".join(paragraphs)))
    return chunks
