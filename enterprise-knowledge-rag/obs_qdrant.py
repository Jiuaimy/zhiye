"""Persistent, opt-in OBS passage search using Qdrant dense and BM25 sparse fields."""
import argparse
from contextlib import closing
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from math import log1p
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np
import onnxruntime as ort
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

from knowledge import ROOT
from rag import Chunk, Match
from vector_search import EMBEDDER_DIR, RERANK_LIMIT, get_model, embed, obs_query, passage_text, tokenize

COLLECTION = "obs_passages_v1"
PREFETCH = 24
FORMAT = 1
SMALL_EXPORT = ROOT / "data/embeddings/models/models--Qdrant--bge-small-zh-v1.5/snapshots/46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"


def encoder_name():
    name = os.getenv("OBS_QDRANT_ENCODER", "bge-m3")
    if name not in {"bge-m3", "bge-small-zh-v1.5"}:
        raise ValueError("Unknown Qdrant OBS encoder")
    return name


def small_export():
    return Path(os.getenv("OBS_QDRANT_SMALL_MODEL", SMALL_EXPORT))


@lru_cache(maxsize=1)
def small_model(directory):
    tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
    tokenizer.enable_padding(pad_id=0,pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=224)
    options = ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    session = ort.InferenceSession(str(directory/"model_optimized.onnx"),
                                   sess_options=options,providers=["CPUExecutionProvider"])
    return tokenizer,session


def encode(texts,name,*,query=False):
    if name=="bge-m3":
        return embed(texts)
    tokenizer,session=small_model(small_export())
    if query:
        texts=["为这个句子生成表示以用于检索相关文章："+text for text in texts]
    batches=[]
    for start in range(0,len(texts),12):
        tokens=tokenizer.encode_batch(texts[start:start+12])
        arrays={key:np.asarray([getattr(t,attr) for t in tokens],dtype=np.int64)
                for key,attr in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
        hidden=session.run(None,arrays)[0][:,0,:]
        batches.append(hidden / np.maximum(np.linalg.norm(hidden,axis=1,keepdims=True),1e-9))
    return np.concatenate(batches)


def location():
    directory="obs-qdrant-small" if encoder_name()!="bge-m3" else "obs-qdrant"
    return Path(os.getenv("OBS_QDRANT_PATH", ROOT / "data" / directory))


def counts(texts):
    return [Counter(tokenize(text)) for text in texts]


def corpus_terms(rows):
    df = Counter(term for row in rows for term in row)
    vocab = {term: (i, log1p((len(rows)-n+.5)/(n+.5)))
             for i, (term,n) in enumerate(sorted(df.items()))}
    average = max(1, sum(sum(row.values()) for row in rows) / len(rows))
    return vocab, average


def sparse_doc(row, vocab, average):
    norm = 1.5 * (.25+.75*sum(row.values())/average)
    pairs = sorted((vocab[term][0], 2.5*tf/(tf+norm)) for term,tf in row.items())
    return models.SparseVector(indices=[i for i,_ in pairs], values=[value for _,value in pairs])


def sparse_query(text, vocab):
    pairs = sorted(vocab[term] for term in set(tokenize(text)) if term in vocab)
    return models.SparseVector(indices=[i for i,_ in pairs], values=[value for _,value in pairs])


def write_json(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False)
    Path(stream.name).replace(path)


def build(chunks, root):
    if not chunks:
        raise ValueError("Empty OBS corpus")
    root.mkdir(parents=True,exist_ok=True)
    payloads = [asdict(chunk) for chunk in chunks]
    texts = [passage_text(chunk) for chunk in chunks]
    signature = sha256(json.dumps(payloads, ensure_ascii=False,sort_keys=True).encode())
    name=encoder_name()
    dimensions=1024 if name=="bge-m3" else 512
    weights=EMBEDDER_DIR/"model.onnx" if name=="bge-m3" else small_export()/"model_optimized.onnx"
    with weights.open("rb") as model:
        while data := model.read(1024*1024):
            signature.update(data)
    stamp = {"version": FORMAT, "digest": signature.hexdigest(), "count": len(chunks)}
    if name!="bge-m3":
        stamp["encoder"]=name
    marker = root/"build.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf8")) != stamp:
        raise ValueError("Index content changed. Choose a separate OBS_QDRANT_PATH.")
    write_json(marker,stamp)
    vocab,average = corpus_terms(counts(texts))
    # Group similar lengths to reduce padding, while keeping source IDs stable.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    offset = root/"offset.json"
    progress = json.loads(offset.read_text(encoding="utf8")) if offset.exists() else 0
    with closing(QdrantClient(path=str(root/"store"))) as db:
        if not db.collection_exists(COLLECTION):
            if progress:
                raise RuntimeError("Index store missing but build checkpoint exists")
            db.create_collection(COLLECTION,
                vectors_config={"dense":models.VectorParams(size=dimensions,distance=models.Distance.DOT)},
                sparse_vectors_config={"bm25":models.SparseVectorParams()})
        for start in range(progress,len(order),96):
            ids = order[start:start+96]
            encoded = encode([texts[i] for i in ids],name)
            points = [models.PointStruct(id=i,
                vector={"dense":vector.tolist(),"bm25":sparse_doc(Counter(tokenize(texts[i])),vocab,average)},
                payload=payloads[i]) for i,vector in zip(ids,encoded,strict=True)]
            db.upsert(COLLECTION,points,wait=True)
            write_json(offset,start+len(ids))
            print(f"{start+len(ids)}/{len(order)} passages",flush=True)
        assert db.count(COLLECTION,exact=True).count == len(chunks)
    write_json(root/"vocab.json",vocab)
    write_json(root/"ready.json",stamp)


class PassageIndex:
    def __init__(self, root):
        if not (root/"ready.json").is_file():
            raise ValueError("Qdrant OBS build has not completed")
        self.vocab = json.loads((root/"vocab.json").read_text(encoding="utf8"))
        self.db = QdrantClient(path=str(root/"store"),force_disable_check_same_thread=True)
        meta = json.loads((root/"ready.json").read_text(encoding="utf8"))
        self.indexed = meta["count"]
        self.encoder = meta.get("encoder","bge-m3")
        if self.encoder!=encoder_name():
            raise ValueError("Qdrant OBS query encoder differs from the built index")
        if self.db.count(COLLECTION,exact=True).count != self.indexed:
            raise ValueError("Qdrant OBS index count mismatch")

    def search(self, question, top_k):
        query = obs_query(question)
        dense = encode([query],self.encoder,query=True)[0].tolist()
        sparse = sparse_query(query,self.vocab)
        prefetch = [models.Prefetch(query=dense,using="dense",limit=PREFETCH)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse,using="bm25",limit=PREFETCH))
        points = self.db.query_points(COLLECTION,prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=RERANK_LIMIT,with_payload=True).points
        if not points:
            return []
        chunks = [Chunk(**p.payload) for p in points]
        pairs = [(query,passage_text(c)) for c in chunks]
        model = get_model(reranker=True)
        scores = np.concatenate([model.run(pairs[i:i+4]).reshape(-1)
                                 for i in range(0,len(pairs),4)])
        order = np.argsort(-scores,kind="stable")[:top_k]
        terms = set(tokenize(query))
        return [Match(chunks[i],float(scores[i]),tuple(sorted(terms.intersection(tokenize(pairs[i][1])))))
                for i in order]


@lru_cache(maxsize=1)
def index():
    return PassageIndex(location())


_search_lock = Lock()


def search_passages(question, top_k):
    # Local Qdrant and the ONNX tokenizer are shared by FastAPI worker threads.
    with _search_lock:
        return index().search(question, top_k)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["build"])
    parser.parse_args()
    from app import local_chunks
    build([chunk for chunk in local_chunks if chunk.scope=="obs"], location())
