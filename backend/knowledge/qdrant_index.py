"""沿用原 obs_qdrant.py 的 BGE-M3 + BM25 持久化建库流程。"""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from backend.config import INDEX_DIR, KNOWLEDGE_DIR, MODEL_DIR

from .bm25 import corpus_terms, counts, sparse_doc
from .chunking import LEXICAL_UNIT
from .embeddings import DIMENSIONS, MAX_TOKENS, embed
from .json_files import write_json
from .text import passage_text

COLLECTION = "obs_passages_v1"
UPSERT_BATCH_SIZE = 96
FORMAT = 1


def load_chunks(path: Path) -> list[dict]:
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError("片段文件不能为空")
    ids = set()
    for chunk in chunks:
        if chunk.get("needs_review") or chunk.get("merged_into"):
            raise ValueError("输入中存在待检查或续页占位，请先运行 build_chunks.py")
        if not chunk["text"].strip() or len(LEXICAL_UNIT.findall(chunk["text"])) > 320:
            raise ValueError("输入不符合原 PDF 的320计数单元切分规则")
        if chunk["chunk_id"] in ids:
            raise ValueError(f"片段编号重复：{chunk['chunk_id']}")
        ids.add(chunk["chunk_id"])
    return chunks


def build_stamp(chunks: list[dict], model_dir: Path) -> dict:
    signature = sha256(
        json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )
    # 同时校验权重与分词器，避免重试时混用不同编码器。
    for name in ("model.onnx", "tokenizer.json"):
        with (model_dir / name).open("rb") as stream:
            while data := stream.read(1024 * 1024):
                signature.update(data)
    return {
        "version": FORMAT,
        "digest": signature.hexdigest(),
        "count": len(chunks),
        "encoder": "bge-m3",
        "dimensions": DIMENSIONS,
        "max_tokens": MAX_TOKENS,
        "dense_distance": "Dot",
        "sparse": "bm25",
    }


def build(chunks: list[dict], root: Path, model_dir: Path) -> dict:
    if not chunks:
        raise ValueError("OBS 语料不能为空")
    stamp = build_stamp(chunks, model_dir)
    texts = [passage_text(chunk) for chunk in chunks]
    rows = counts(texts)
    vocab, average = corpus_terms(rows)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    root.mkdir(parents=True, exist_ok=True)

    marker = root / "build.json"
    offset = root / "offset.json"

    # Qdrant Local 的独占锁同时保护本目录的构建检查点。
    with closing(QdrantClient(path=str(root / "store"))) as db:
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != stamp:
            raise ValueError("语料或模型发生变化，请通过 --index-dir 指定新的索引目录")

        progress = json.loads(offset.read_text(encoding="utf-8")) if offset.exists() else 0
        if type(progress) is not int or not 0 <= progress <= len(order):
            raise ValueError("索引构建进度文件不合法")

        if not db.collection_exists(COLLECTION):
            if progress:
                raise RuntimeError("已有构建检查点，但 Qdrant 集合不存在")
            db.create_collection(
                collection_name=COLLECTION,
                vectors_config={
                    "dense": models.VectorParams(
                        size=DIMENSIONS,
                        distance=models.Distance.DOT,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams()
                },
            )
        else:
            params = db.get_collection(COLLECTION).config.params
            if not isinstance(params.vectors, dict):
                raise ValueError("已存在的集合缺少原项目的命名稠密向量")
            dense = params.vectors.get("dense")
            if (
                dense is None
                or dense.size != DIMENSIONS
                or dense.distance != models.Distance.DOT
                or "bm25" not in (params.sparse_vectors or {})
            ):
                raise ValueError("已存在的集合与原项目的 dense/bm25 配置不符")

        write_json(marker, stamp)
        for start in range(progress, len(order), UPSERT_BATCH_SIZE):
            ids = order[start:start + UPSERT_BATCH_SIZE]
            encoded = embed([texts[i] for i in ids], model_dir)
            if encoded.shape != (len(ids), DIMENSIONS) or not np.isfinite(encoded).all():
                raise ValueError("稠密向量数量、维度或数值不合法")
            points = []
            for i, vector in zip(ids, encoded, strict=True):
                points.append(models.PointStruct(
                    id=i,
                    vector={
                        "dense": vector.tolist(),
                        "bm25": sparse_doc(rows[i], vocab, average),
                    },
                    payload=chunks[i],
                ))
            db.upsert(
                collection_name=COLLECTION,
                points=points,
                wait=True,
            )
            write_json(offset, start + len(ids))
            print(f"{start + len(ids)}/{len(order)} passages", flush=True)

        stored_count = db.count(COLLECTION, exact=True).count
        if stored_count != len(chunks):
            raise RuntimeError(f"索引数量不符，期望{len(chunks)}，实际{stored_count}")

    write_json(root / "vocab.json", vocab)
    write_json(root / "bm25.json", {"average_length": average, "k1": 1.5, "b": .75})
    write_json(root / "ready.json", stamp)
    print(f"集合：{COLLECTION}")
    print(f"稠密向量：{DIMENSIONS}维，最大输入{MAX_TOKENS} tokens")
    print(f"BM25词表：{len(vocab)}个词项")
    print(f"入库片段：{stored_count}")
    print(f"索引目录：{root}")
    return stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks", type=Path, default=KNOWLEDGE_DIR / "chunks_reviewed.json",
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()
    chunks = load_chunks(args.chunks.resolve())
    build(chunks, args.index_dir.resolve(), args.model_dir.resolve())


if __name__ == "__main__":
    main()
