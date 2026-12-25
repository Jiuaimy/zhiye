"""文本拼接及分词沿用 enterprise-knowledge-rag/vector_search.py。"""

import re

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*|[\u3400-\u9fff]+")


def passage_text(chunk: dict) -> str:
    heading = chunk.get("topic") or chunk["section"]
    return f"{chunk['title']}\n{heading}\n{chunk['text']}"


def tokenize(text: str):
    for word in TOKEN_PATTERN.findall(text.lower()):
        if word[0].isascii() or len(word) == 1:
            yield word
        else:
            yield from (word[i:i + 2] for i in range(len(word) - 1))
