"""计算 BM25 检索使用的词项权重。"""

from collections import Counter
from math import log1p

from qdrant_client import models

from .text import tokenize


def counts(texts):
    return [Counter(tokenize(text)) for text in texts]


def corpus_terms(rows):
    if not rows:
        raise ValueError("BM25 语料不能为空")
    df = Counter(term for row in rows for term in row)
    vocab = {
        term: (i, log1p((len(rows) - n + .5) / (n + .5)))
        for i, (term, n) in enumerate(sorted(df.items()))
    }
    average = max(1, sum(sum(row.values()) for row in rows) / len(rows))
    return vocab, average


def sparse_doc(row, vocab, average):
    norm = 1.5 * (.25 + .75 * sum(row.values()) / average)
    pairs = sorted(
        (vocab[term][0], 2.5 * tf / (tf + norm))
        for term, tf in row.items()
    )
    return models.SparseVector(
        indices=[i for i, _ in pairs],
        values=[value for _, value in pairs],
    )


def sparse_query(text, vocab):
    pairs = sorted(
        vocab[term]
        for term in set(tokenize(text))
        if term in vocab
    )
    return models.SparseVector(
        indices=[i for i, _ in pairs],
        values=[value for _, value in pairs],
    )
