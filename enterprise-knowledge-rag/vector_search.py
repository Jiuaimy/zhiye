from array import array
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import log1p
from pathlib import Path
import re
import os

import numpy as np
import onnxruntime as ort
from pymilvus.exceptions import MilvusException
from tokenizers import Tokenizer

from knowledge import ROOT
from milvus_store import COLLECTION, DIMENSIONS, client, delete_vectors, existing_ids, initialize, search_documents, write_vectors
from rag import Chunk, Match


EMBEDDING_DIR = ROOT / "data" / "embeddings"
LEGACY_INDEX_PATH = EMBEDDING_DIR / "bge-m3-document-index.npz"
EMBEDDER_DIR = EMBEDDING_DIR / "bge-m3-int8"
RERANKER_DIR = EMBEDDING_DIR / "reranker-v2-m3-int8"
DOCUMENT_LIMIT = 12
PASSAGES_PER_DOCUMENT = 1
RECALL_LIMIT = 24
RERANK_LIMIT = 16
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*|[\u3400-\u9fff]+")
OBS_QUERY_TERMS = (
    (r"同名.{0,12}(?:上传|覆盖)|上传.{0,12}同名", "同名对象 上传同名文件"),
    (r"桶.{0,16}(?:改名|重命名|修改名)", "桶名称 修改名称"),
    (r"归档.{0,16}(?:下载|读取|访问|取回)|(?:下载|读取|取回).{0,12}归档", "归档存储 对象恢复 恢复归档"),
    (r"(?:到期|过期|定时|定期|自动).{0,8}(?:删除|清理|清除)", "生命周期规则 过期删除 定期删除"),
    (r"(?:多个|一批|批量|同时|一次).{0,10}下载|下载.{0,8}(?:多个|一批)", "批量下载 管理工具"),
    (r"REST(?:ful)?\s*API", "API参考"),
    (r"(?:限时|临时|签名|分享|过期).{0,3}链接", "临时URL 签名URL"),
    (r"没(?:有)?(?:华为云)?账号|无需账号", "第三方 无安全凭证"),
    (r"删(?:掉|除).{0,6}桶(?!中|内|里|策略|标签|下)|桶(?:整个|全部|直接)?删掉", "删除桶"),
    (r"多版本", "多版本控制 历史版本 删除标记"),
    (r"往本地拉|拉到本地", "下载"),
    (r"整目录|整个目录|整个文件夹", "文件夹 批量"),
    (r"挂(?:成|为|到|盘)|挂载", "挂载"),
    (r"Windows\s+Server", "Windows服务器"),
)


class OnnxTextModel:
    def __init__(self, directory: Path, max_tokens: int):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.inputs = {value.name for value in self.session.get_inputs()}
        self.output = self.session.get_outputs()[0].name

    def run(self, texts: list) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(texts)
        values = {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        }
        return self.session.run([self.output], {key: values[key] for key in self.inputs})[0]


@lru_cache(maxsize=2)
def get_model(reranker: bool = False) -> OnnxTextModel:
    return OnnxTextModel(RERANKER_DIR if reranker else EMBEDDER_DIR, 384 if reranker else 224)


def embed(texts: list[str]) -> np.ndarray:
    model = get_model()
    vectors = np.concatenate([model.run(texts[start:start + 6]) for start in range(0, len(texts), 6)])
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def document_inputs(chunks: list[Chunk]) -> dict[str, str]:
    passages = {}
    for chunk in chunks:
        passages.setdefault(chunk.url, f"{chunk.title}\n{chunk.section}\n{chunk.text[:420]}")
    return passages


def passage_text(chunk: Chunk) -> str:
    heading = chunk.topic or chunk.section
    return f"{chunk.title}\n{heading}\n{chunk.text}"


def passage_key(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def vector_documents(chunks: list[Chunk]) -> dict[str, tuple[str, str, str]]:
    scopes = {chunk.url: chunk.scope for chunk in chunks}
    return {
        passage_key(f"{url}\0{text}"): (url, scopes[url], text)
        for url, text in document_inputs(chunks).items()
    }


def ensure_vectors(documents: dict[str, tuple[str, str, str]], legacy: dict | None = None) -> None:
    present = existing_ids(list(documents))
    pending = sorted(set(documents) - present, key=lambda key: len(documents[key][2]))
    for start in range(0, len(pending), 48):
        keys = pending[start:start + 48]
        cached = {key: legacy[passage_key(documents[key][2])] for key in keys if legacy and passage_key(documents[key][2]) in legacy}
        missing = [key for key in keys if key not in cached]
        if missing:
            cached.update(zip(missing, embed([documents[key][2] for key in missing]), strict=True))
        write_vectors([
            {"id": key, "document_url": documents[key][0], "scope": documents[key][1], "vector": cached[key].tolist()}
            for key in keys
        ])


def build_index(chunks: list[Chunk]) -> None:
    initialize()
    legacy = {}
    if LEGACY_INDEX_PATH.is_file():
        with np.load(LEGACY_INDEX_PATH, allow_pickle=False) as data:
            keys, vectors = data["keys"], data["vectors"]
            if vectors.shape != (len(keys), DIMENSIONS):
                raise ValueError("旧索引维度与 BGE-M3 不匹配。")
            legacy = dict(zip(keys.tolist(), vectors, strict=True))
    documents = vector_documents(chunks)
    ensure_vectors(documents, legacy)
    client().flush(COLLECTION)
    print(f"Milvus 文档向量：{len(existing_ids(list(documents)))}/{len(documents)}", flush=True)


def remove_old_vectors(old_chunks: list[Chunk], new_chunks: list[Chunk]) -> None:
    delete_vectors(sorted(vector_documents(old_chunks).keys() - vector_documents(new_chunks).keys()))


def tokenize(text: str):
    for word in TOKEN_PATTERN.findall(text.lower()):
        if word[0].isascii() or len(word) == 1:
            yield word
        else:
            yield from (word[i:i + 2] for i in range(len(word) - 1))


def obs_query(question: str) -> str:
    extras = [words for pattern, words in OBS_QUERY_TERMS if re.search(pattern, question, re.I)]
    if re.search(r"REST(?:ful)?\s*API", question, re.I) and "下载" in question:
        extras.append("下载对象 GetObject")
    for match in re.finditer(r"([一二三四五六七八九])成", question):
        extras.append(f"{('一二三四五六七八九'.index(match[1]) + 1) * 10}%")
    return " ".join([question, *extras])


def operation_candidate(query: str, chunks: list[Chunk], scores: np.ndarray) -> int | None:
    """Keep one relevant exact operation heading, preferring the requested interface."""
    if "API参考" in query:
        def relevant(chunk):
            return "API参考" in chunk.title and any(
                name in query for name in re.findall(r"-([A-Z][A-Za-z0-9]+)", chunk.topic)
            )
    elif re.search(r"(?:创建|删除|清空|配置|恢复|下载|上传)(?:桶|对象)(?:\s|$)", query):
        def relevant(chunk):
            return ("用户指南" in chunk.title and chunk.topic in query.split()
                    and re.fullmatch(r"(?:创建|删除|清空|配置|恢复|下载|上传)(?:桶|对象)", chunk.topic))
    else:
        return None
    return max((i for i, c in enumerate(chunks) if scores[i] > 0 and relevant(c)),
               key=scores.__getitem__, default=None)


@lru_cache(maxsize=1)
def _bm25_index(texts: tuple[str, ...]):
    # Cache one corpus, never questions. Interleave row and TF in compact buffers.
    postings = defaultdict(lambda: array("I"))
    lengths = np.empty(len(texts))
    for row, text in enumerate(texts):
        counts = Counter(tokenize(text))
        lengths[row] = sum(counts.values())
        for word, count in counts.items():
            postings[word].extend((row, count))
    average = max(float(lengths.mean()), 1) if len(texts) else 1
    return postings, 1.5 * (0.25 + 0.75 * lengths / average)


def bm25_scores(question: str, texts: list[str]) -> tuple[np.ndarray, set[str]]:
    terms = set(tokenize(question))
    postings, norms = _bm25_index(tuple(texts))
    scores = np.zeros(len(texts))
    for word in sorted(terms):
        buffer = postings.get(word)
        if buffer is None:
            continue
        rows, counts = np.frombuffer(buffer, dtype=np.uintc).reshape(-1, 2).T
        idf = log1p((len(texts) - len(rows) + 0.5) / (len(rows) + 0.5))
        scores[rows] += idf * 2.5 * counts / (counts + norms[rows])
    return scores, terms


@lru_cache(maxsize=3)
def _document_matrix(texts: tuple[str, ...]) -> np.ndarray:
    # The portfolio corpus fits in memory. Cache by input, including document revisions.
    return embed(list(texts))


def dense_candidates(question: str, chunks: list[Chunk], lexical_scores: np.ndarray) -> list[int]:
    documents = vector_documents(chunks)
    query = embed([question])[0]
    if os.getenv("OBS_VECTOR_BACKEND") == "memory":
        rows = list(documents.values())
        matrix = _document_matrix(tuple(row[2] for row in rows))
        urls = [rows[i][0] for i in np.argsort(-(matrix @ query), kind="stable")[:DOCUMENT_LIMIT]]
    else:
        ensure_vectors(documents)
        urls = [documents[key][0] for key in search_documents(query.tolist(), list(documents), DOCUMENT_LIMIT)]
    grouped = defaultdict(list)
    selected = set(urls[:DOCUMENT_LIMIT])
    for index, chunk in enumerate(chunks):
        if chunk.url in selected:
            grouped[chunk.url].append(index)
    candidates = [
        index for url in urls[:DOCUMENT_LIMIT]
        for index in sorted(grouped[url], key=lambda item: lexical_scores[item], reverse=True)[:PASSAGES_PER_DOCUMENT]
    ]
    if not candidates:
        return []
    vectors = embed([passage_text(chunks[index]) for index in candidates])
    ranks = np.argsort(-(vectors @ query), kind="stable")[:RECALL_LIMIT]
    return [candidates[index] for index in ranks]


def retrieve_hybrid(question: str, chunks: list[Chunk], top_k: int, *, trace: dict | None = None) -> list[Match]:
    if not chunks:
        return []
    texts = [passage_text(chunk) for chunk in chunks]
    query = obs_query(question) if any(chunk.scope == "obs" for chunk in chunks) else question
    lexical_scores, terms = bm25_scores(query, texts)
    lexical = [int(index) for index in np.argsort(-lexical_scores, kind="stable")[:RECALL_LIMIT] if lexical_scores[index] > 0]
    dense = dense_candidates(query, chunks, lexical_scores)
    fusion = defaultdict(float)
    for ranking in (lexical, dense):
        for rank, index in enumerate(ranking, 1):
            fusion[index] += 1 / (60 + rank)
    # Keep strong keyword matches even when document routing omits their manual.
    fused = sorted(fusion, key=fusion.get, reverse=True)
    operation = operation_candidate(query, chunks, lexical_scores) if query != question else None
    priority = [operation] if operation is not None else []
    pool = list(dict.fromkeys([*priority, *lexical[:4], *fused]))[:RERANK_LIMIT]
    if not pool:
        return []
    model = get_model(reranker=True)
    pairs = [(query, texts[index]) for index in pool]
    scores = np.concatenate([model.run(pairs[start:start + 4]).reshape(-1) for start in range(0, len(pairs), 4)])
    ranked = list(np.argsort(-scores, kind="stable"))
    # Domain expansions can drift toward another client or operation in the
    # cross-encoder. Keep its first three, then interleave strong lexical hits.
    if query != question:
        anchors = [pool.index(i) for i in lexical[:2]]
        ranked = list(dict.fromkeys([*range(len(priority)), *ranked[:3], *anchors, *ranked[3:]]))
    final = ranked[:top_k]
    if trace is not None:
        for key, ranking in (("bm25", lexical), ("dense", dense), ("rrf", pool)):
            trace[key] = [chunks[index] for index in ranking]
        trace["reranked"] = [chunks[pool[index]] for index in np.argsort(-scores, kind="stable")]
        trace["final"] = [chunks[pool[index]] for index in final]
    return [Match(chunks[pool[index]], float(scores[index]), tuple(sorted(terms.intersection(tokenize(texts[pool[index]]))))) for index in final]


def hybrid_ready() -> bool:
    if not all(
        (directory / name).is_file()
        for directory in (EMBEDDER_DIR, RERANKER_DIR)
        for name in ("model.onnx", "tokenizer.json")
    ):
        return False
    if os.getenv("OBS_VECTOR_BACKEND") == "memory":
        return True
    try:
        state = client().get_load_state(COLLECTION, timeout=2)["state"]
        return state.name == "Loaded"
    except MilvusException:
        return False


if __name__ == "__main__":
    from app import local_chunks
    from rag import chunk_sections
    from uploads import uploaded_sections

    build_index(local_chunks + chunk_sections(uploaded_sections()))
