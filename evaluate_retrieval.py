"""离线检索评测（消融实验）：对比 Dense / BM25 / Hybrid(RRF) / Hybrid+Rerank 的 Recall@5、MRR@5 与 P50 延迟。"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
from qdrant_client import models

from backend.config import INDEX_DIR, KNOWLEDGE_DIR, MODEL_DIR, PROJECT_ROOT
from backend.knowledge.bm25 import sparse_query
from backend.knowledge.embeddings import embed
from backend.knowledge.qdrant_index import COLLECTION
from backend.knowledge.search import (
    PREFETCH_LIMIT,
    RERANK_BATCH_SIZE,
    RERANK_LIMIT,
    PassageSearcher,
    obs_query,
)
from backend.knowledge.text import passage_text

DEFAULT_ORIG_EMBEDDINGS = PROJECT_ROOT.parent / "enterprise-knowledge-rag" / "data" / "embeddings"
EVAL_TSV = PROJECT_ROOT.parent / "enterprise-knowledge-rag" / "evaluation" / "obs-retrieval.tsv"
CHUNKS_FILE = KNOWLEDGE_DIR / "chunks_reviewed.json"


def resolve_dir(local_dir: Path, fallback_name: str) -> Path:
    return local_dir if (local_dir / "model.onnx").is_file() else DEFAULT_ORIG_EMBEDDINGS / fallback_name


def evidence_hit(text: str, evidence_expr: str) -> bool:
    """原 evaluation/run.py 口径：'||' 表示任一组锚点成立，'|' 表示同组锚点全部出现。"""
    lowered = text.lower()
    for group in evidence_expr.split("||"):
        anchors = [a.strip().lower() for a in group.split("|") if a.strip()]
        if anchors and all(anchor in lowered for anchor in anchors):
            return True
    return False


def load_covered_questions(chunks_file: Path) -> tuple[list[dict], int]:
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    corpus_texts = [passage_text(c) for c in chunks]
    all_rows = []
    with EVAL_TSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            all_rows.append(row)
    # 只评测答案确实存在于当前语料中的题目，保证分母客观
    covered = [
        row for row in all_rows
        if any(evidence_hit(t, row["evidence"]) for t in corpus_texts)
    ]
    return covered, len(all_rows)


def search_mode(searcher: PassageSearcher, question: str, mode: str, top_k: int = 5) -> list[dict]:
    query = obs_query(question)
    if mode == "dense_only":
        dense = embed([query], searcher.model_dir)[0].tolist()
        pts = searcher.db.query_points(
            collection_name=COLLECTION, query=dense, using="dense", limit=top_k, with_payload=True,
        ).points
        return [p.payload for p in pts]

    if mode == "bm25_only":
        sparse = sparse_query(query, searcher.vocab)
        if not sparse.indices:
            return []
        pts = searcher.db.query_points(
            collection_name=COLLECTION, query=sparse, using="bm25", limit=top_k, with_payload=True,
        ).points
        return [p.payload for p in pts]

    if mode == "hybrid_rrf":
        dense = embed([query], searcher.model_dir)[0].tolist()
        sparse = sparse_query(query, searcher.vocab)
        prefetch = [models.Prefetch(query=dense, using="dense", limit=PREFETCH_LIMIT)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse, using="bm25", limit=PREFETCH_LIMIT))
        pts = searcher.db.query_points(
            collection_name=COLLECTION,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        ).points
        return [p.payload for p in pts]

    if mode == "hybrid_rerank":
        dense = embed([query], searcher.model_dir)[0].tolist()
        sparse = sparse_query(query, searcher.vocab)
        prefetch = [models.Prefetch(query=dense, using="dense", limit=PREFETCH_LIMIT)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse, using="bm25", limit=PREFETCH_LIMIT))
        pts = searcher.db.query_points(
            collection_name=COLLECTION,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=RERANK_LIMIT,
            with_payload=True,
        ).points
        if not pts:
            return []
        payloads = [p.payload for p in pts]
        pairs = [(query, passage_text(c)) for c in payloads]
        scores = np.concatenate([
            searcher.reranker.run(pairs[i:i + RERANK_BATCH_SIZE]).reshape(-1)
            for i in range(0, len(pairs), RERANK_BATCH_SIZE)
        ])
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [payloads[i] for i in order]

    raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_FILE)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()

    chunks_path = args.chunks.resolve()
    index_dir = args.index_dir.resolve()
    questions, total = load_covered_questions(chunks_path)
    print(f"评测题集：{EVAL_TSV.name}（总计 {total} 题，当前语料 {chunks_path.name} 覆盖 {len(questions)} 题）\n", flush=True)

    model_dir = resolve_dir(MODEL_DIR, "bge-m3-int8")
    reranker_dir = resolve_dir(KNOWLEDGE_DIR / "models" / "reranker-v2-m3-int8", "reranker-v2-m3-int8")
    searcher = PassageSearcher(index_dir=index_dir, model_dir=model_dir, reranker_dir=reranker_dir)
    try:
        # 预热 ONNX 模型，避免首题冷启动影响 P50
        search_mode(searcher, questions[0]["question"], "hybrid_rerank", top_k=5)

        print(f"{'检索方案':<16} {'Recall@5':<14} {'MRR@5':<10} {'P50(ms)':<10} {'漏召回题号'}")
        print("-" * 70)
        for mode in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"):
            hits = 0
            rr_sum = 0.0
            latencies = []
            missed = []
            for row in questions:
                t0 = time.monotonic()
                results = search_mode(searcher, row["question"], mode, top_k=5)
                latencies.append((time.monotonic() - t0) * 1000)
                rank = next(
                    (i for i, c in enumerate(results, 1) if evidence_hit(passage_text(c), row["evidence"])),
                    0,
                )
                if rank:
                    hits += 1
                    rr_sum += 1.0 / rank
                else:
                    missed.append(row["id"])
            recall = hits / len(questions)
            mrr = rr_sum / len(questions)
            p50 = statistics.median(latencies)
            missed_str = ", ".join(missed) if missed else "无"
            print(f"{mode:<16} {hits}/{len(questions)} ({recall:>5.1%})   {mrr:<10.4f} {p50:<10.1f} {missed_str}")
    finally:
        searcher.close()


if __name__ == "__main__":
    main()
