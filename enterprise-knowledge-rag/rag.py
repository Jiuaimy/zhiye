import re
from dataclasses import dataclass


TOPICS = {
    "flight": ("机票 航班 飞机", r"flights?|airfare|airline"),
    "advance": ("提前 提前多久", r"in advance|early|advance purchase"),
    "hotel": ("酒店 住宿 旅馆", r"hotels?|lodging|accommodation"),
    "meals": ("餐费 吃饭 餐饮 用餐 每餐", r"meals?|food"),
    "daily": ("每天 一天 每日", r"per day|daily"),
    "team": ("团队 聚餐", r"team events|per person"),
    "transport": ("打车 网约车 停车 地面交通", r"taxi|rideshare|uber|lyft|parking|ground transportation"),
    "training": ("培训 学习 课程", r"g&d|training|learning|course"),
    "receipts": ("票据 证明 材料 收据 凭证", r"proof|receipts?|supporting documentation"),
    "approval": ("审批 批准 审核", r"approv\w*"),
    "reimburse": ("报销 提交", r"reimburs\w*|submit\w*"),
    "booking": ("订票 预订 订酒店 订机票", r"book\w*|reserv\w*|navan travel"),
}
TOPIC_PATTERNS = {topic: re.compile(rf"\b(?:{english})\b", re.I) for topic, (_, english) in TOPICS.items()}
ENGLISH_STOP_WORDS = set("a an the is are do does how what where when who can i my to for of in on much many should it and with gitlab".split())
HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
LEXICAL_UNIT = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+")
MODEL_PATTERN = re.compile(r"(?<![a-z0-9])[a-z]{1,8}-?\d[a-z0-9]*(?:-[a-z0-9]+)*(?![a-z0-9])", re.I)


def chinese_ngrams(text: str) -> set[str]:
    return {
        run[index:index + size]
        for run in HAN_RUN.findall(text)
        for size in (2, 3)
        for index in range(len(run) - size + 1)
    }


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


@dataclass(frozen=True)
class Match:
    chunk: Chunk
    score: int | float
    terms: tuple[str, ...]


def match_manual_models(question: str, chunks: list[Chunk]) -> list[Chunk]:
    def model_codes(text: str) -> set[str]:
        text = text.translate(str.maketrans("‐‑–—", "----"))
        return {code.lower().replace("-", "") for code in MODEL_PATTERN.findall(text)}

    codes = model_codes(question)
    if not codes:
        return chunks
    scores = {title: len(codes & model_codes(title)) for title in {chunk.title for chunk in chunks}}
    best = max(scores.values(), default=0)
    return [chunk for chunk in chunks if scores[chunk.title] == best] if best else chunks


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


def retrieve(question: str, chunks: list[Chunk], top_k: int = 3) -> list[Match]:
    query_topics = {
        topic for topic, (aliases, _) in TOPICS.items()
        if any(alias in question for alias in aliases.split()) or TOPIC_PATTERNS[topic].search(question)
    }
    query_words = set(re.findall(r"[a-z]{3,}", question.lower())) - ENGLISH_STOP_WORDS
    query_ngrams = chinese_ngrams(question)
    # Generic process words alone are weak evidence of a relevant passage.
    specific_topics = query_topics - {"booking", "reimburse", "approval"}
    if not specific_topics and not query_words and not query_ngrams:
        return []

    matches = []
    for chunk in chunks:
        exact = query_words & set(re.findall(r"[a-z]{3,}", chunk.text.lower())) if query_words else set()
        chinese_heading = {word for word in query_ngrams if word in chunk.section}
        chinese_matches = chinese_heading | {word for word in query_ngrams if word in chunk.text}
        matched_topics = set()
        score = 0
        for topic in query_topics:
            pattern = TOPIC_PATTERNS[topic]
            in_heading = bool(pattern.search(chunk.section))
            in_body = bool(pattern.search(chunk.text))
            if in_heading or in_body:
                matched_topics.add(topic)
                score += (1 if in_body else 0) + (2 if in_heading else 0)
        if not (matched_topics & specific_topics or exact or chinese_matches):
            continue
        chinese_terms = sorted(chinese_matches, key=lambda word: (-len(word), word))[:8]
        terms = tuple(sorted(matched_topics | exact) + chinese_terms)
        score += len(exact) + len(chinese_matches) + len(chinese_heading)
        matches.append(Match(chunk, score, terms))

    return sorted(matches, key=lambda match: match.score, reverse=True)[:top_k]
