"""Query-aware, contiguous source windows. Does not generate or cache replies."""
import re

WORDS = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u3400-\u9fff]+")
BREAK = re.compile(r"[。！？；!?]|(?=●|步骤\d|\d+\.\d+\s)")


def terms(text: str) -> set[str]:
    result = set()
    for word in WORDS.findall(text.casefold()):
        if word.isascii():
            result.add(word)
        else:
            result.update(word[i:i+2] for i in range(len(word)-1))
    return result


def excerpt(question: str, text: str, limit: int = 175) -> str:
    """Score compact spans, then leave space after a matched heading for its answer."""
    body = " ".join(text.split())
    if len(body) <= limit:
        return body
    query = terms(question) - {"obs", "如何", "什么", "怎么", "是否", "可以", "能否", "需要"}
    breaks = sorted({0, len(body), *(m.end() for m in BREAK.finditer(body))})
    # A long PDF table may have no sentence boundaries at all.
    starts = sorted(set(breaks[:-1]).union(range(0, len(body), 32)))
    def score(start):
        overlap = terms(body[start:start+88]) & query
        return sum(3 if t.isascii() else 1 for t in overlap), start in breaks, -start

    anchor = max(starts, key=score)
    start = max(0, min(len(body)-limit, anchor-20))
    # Avoid splitting a sentence when doing so would not hide the matching phrase.
    nearby = [i for i in breaks if start-18 <= i <= min(anchor, start+20)]
    if nearby:
        start = min(nearby, key=lambda i: abs(i-start))
    end = min(start+limit,len(body))
    endings = [i for i in breaks if end-24 <= i <= end]
    if endings:
        end = max(endings)
    return ("…" if start else "") + body[start:end].strip() + ("…" if end<len(body) else "")

