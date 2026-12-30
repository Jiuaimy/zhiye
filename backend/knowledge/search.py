"""混合检索 + RRF 融合 + Cross-Encoder 重排，对照原 obs_qdrant.py 与 vector_search.py。"""

import json
import re
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from backend.config import INDEX_DIR, MODEL_DIR

from .bm25 import sparse_query
from .embeddings import OnnxTextModel, embed
from .qdrant_index import COLLECTION
from .text import passage_text, tokenize

PREFETCH_LIMIT = 24
RERANK_LIMIT = 16
RERANK_MAX_TOKENS = 384
RERANK_BATCH_SIZE = 4

# 沿用原 enterprise-knowledge-rag/vector_search.py 的 OBS 领域同义词扩展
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


def obs_query(question: str) -> str:
    extras = [words for pattern, words in OBS_QUERY_TERMS if re.search(pattern, question, re.I)]
    if re.search(r"REST(?:ful)?\s*API", question, re.I) and "下载" in question:
        extras.append("下载对象 GetObject")
    for match in re.finditer(r"([一二三四五六七八九])成", question):
        extras.append(f"{('一二三四五六七八九'.index(match[1]) + 1) * 10}%")
    return " ".join([question, *extras])


def pdf_citation(chunk: dict) -> dict | None:
    filename = chunk.get("filename") or Path(chunk.get("source_pdf") or "").name
    if not filename.lower().endswith(".pdf") or Path(filename).name != filename:
        return None
    pages = chunk.get("pages") or [chunk.get("page")]
    pages = sorted({page for page in pages if type(page) is int and page > 0})
    if not pages:
        match = re.search(r"第\s*([1-9]\d*)\s*页", chunk["section"])
        if not match:
            return None
        pages = [int(match[1])]
    return {"filename": filename, "pages": pages}


class PassageSearcher:
    def __init__(
        self,
        index_dir: Path = INDEX_DIR,
        model_dir: Path = MODEL_DIR,
        reranker_dir: Path | None = None,
    ):
        ready_file = index_dir / "ready.json"
        if not ready_file.is_file():
            raise ValueError(f"索引未就绪，请先运行 build_index.py：{index_dir}")
        self.meta = json.loads(ready_file.read_text(encoding="utf-8"))
        self.vocab = json.loads((index_dir / "vocab.json").read_text(encoding="utf-8"))
        self.model_dir = model_dir
        self.reranker = OnnxTextModel(reranker_dir, RERANK_MAX_TOKENS) if reranker_dir else None
        self.db = QdrantClient(
            path=str(index_dir / "store"),
            force_disable_check_same_thread=True,
        )
        if self.db.count(COLLECTION, exact=True).count != self.meta["count"]:
            raise ValueError("Qdrant 实际点数与 ready.json 记录不一致")

    def close(self) -> None:
        self.db.close()

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        query = obs_query(question)
        dense = embed([query], self.model_dir)[0].tolist()
        sparse = sparse_query(query, self.vocab)

        prefetch = [models.Prefetch(query=dense, using="dense", limit=PREFETCH_LIMIT)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse, using="bm25", limit=PREFETCH_LIMIT))

        points = self.db.query_points(
            collection_name=COLLECTION,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=RERANK_LIMIT,
            with_payload=True,
        ).points
        if not points:
            return []

        payloads = [p.payload for p in points]
        if self.reranker is not None:
            pairs = [(query, passage_text(c)) for c in payloads]
            scores = np.concatenate([
                self.reranker.run(pairs[i:i + RERANK_BATCH_SIZE]).reshape(-1)
                for i in range(0, len(pairs), RERANK_BATCH_SIZE)
            ])
            order = np.argsort(-scores, kind="stable")[:top_k]
            ranked = [(payloads[i], float(scores[i])) for i in order]
        else:
            ranked = [(p.payload, float(p.score)) for p in points[:top_k]]

        query_terms = set(tokenize(query))
        results = []
        for chunk, score in ranked:
            matched = sorted(query_terms.intersection(tokenize(passage_text(chunk))))
            results.append({
                "score": round(score, 4),
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "section": chunk["section"],
                "pages": chunk.get("pages", []),
                "citation": pdf_citation(chunk),
                "matched_terms": matched[:8],
                "text": chunk["text"],
            })
        return results