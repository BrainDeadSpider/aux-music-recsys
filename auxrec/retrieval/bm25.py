"""BM25 over track documents, implemented from the formula.

    score(q, d) = Σ_{t ∈ q}  idf(t) · ( f(t,d)·(k1+1) ) /
                              ( f(t,d) + k1·(1 - b + b·|d|/avgdl) )

    idf(t) = ln( (N - n_t + 0.5) / (n_t + 0.5) + 1 )

Implementation note that matters for latency: the per-term weight above does not
depend on the query, so the whole thing is precomputed once into a sparse
``(n_terms x n_docs)`` matrix.  Scoring a query is then a single sparse
matrix–vector product — microseconds, not a loop over documents.

Why lexical retrieval at all, in 2026
-------------------------------------
It is the baseline dense retrieval has to *earn its cost against*.  BM25 wins
on exact and rare tokens — artist names, track titles, "shoegaze", a specific
album — which is exactly the traffic a music query gets.  It has no training
step, no embedding bill, no index to keep in sync, and when it returns something
absurd you can read the reason off the term weights.  Dense retrieval wins on
paraphrase and on concepts the vocabulary doesn't contain ("music for a rainy
evening"), which is why the production path is hybrid rather than either alone.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .text import tokenize


@dataclass
class BM25Index:
    W: sp.csr_matrix           # (n_terms, n_docs) precomputed weights
    vocab: dict[str, int]
    doc_len: np.ndarray
    idf: np.ndarray
    k1: float
    b: float

    @property
    def n_docs(self) -> int:
        return self.W.shape[1]

    # ---- query -----------------------------------------------------------
    def score(self, query: str | list[str]) -> np.ndarray:
        """Dense score vector over documents for one query."""
        terms = query if isinstance(query, list) else tokenize(query)
        rows = [self.vocab[t] for t in terms if t in self.vocab]
        if not rows:
            return np.zeros(self.n_docs, dtype=np.float32)
        tf = Counter(rows)
        idx = np.fromiter(tf.keys(), dtype=np.int64, count=len(tf))
        w = np.fromiter(tf.values(), dtype=np.float32, count=len(tf))
        q = sp.csr_matrix((w, (np.zeros_like(idx), idx)), shape=(1, self.W.shape[0]))
        return np.asarray((q @ self.W).todense(), dtype=np.float32).ravel()

    def top_k(self, query: str | list[str], k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        s = self.score(query)
        kk = min(k, s.size)
        part = np.argpartition(-s, kth=kk - 1)[:kk]
        order = part[np.argsort(-s[part])]
        return order, s[order]

    def explain(self, query: str, doc: int, top_terms: int = 6) -> list[tuple[str, float]]:
        """Per-term contribution — the debuggability that dense retrieval lacks."""
        inv = {v: k for k, v in self.vocab.items()}
        terms = [t for t in tokenize(query) if t in self.vocab]
        col = self.W[:, doc].tocoo()
        contrib = {inv[r]: float(v) for r, v in zip(col.row, col.data)}
        pairs = [(t, contrib.get(t, 0.0)) for t in dict.fromkeys(terms)]
        return sorted(pairs, key=lambda x: -x[1])[:top_terms]


def build_bm25(documents: list[str], k1: float = 1.5, b: float = 0.75,
               min_df: int = 1) -> BM25Index:
    tokenized = [tokenize(d) for d in documents]
    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}

    n_docs = len(documents)
    doc_len = np.array([len(t) for t in tokenized], dtype=np.float32)
    avgdl = float(doc_len.mean()) if n_docs else 1.0
    avgdl = max(avgdl, 1e-6)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    n_t = np.zeros(len(vocab), dtype=np.float64)

    for d, toks in enumerate(tokenized):
        tf = Counter(t for t in toks if t in vocab)
        if not tf:
            continue
        denom_const = k1 * (1.0 - b + b * doc_len[d] / avgdl)
        for t, f in tf.items():
            i = vocab[t]
            rows.append(i)
            cols.append(d)
            vals.append(f * (k1 + 1.0) / (f + denom_const))
            n_t[i] += 1

    idf = np.log((n_docs - n_t + 0.5) / (n_t + 0.5) + 1.0)
    W = sp.csr_matrix((np.asarray(vals, dtype=np.float32),
                       (np.asarray(rows), np.asarray(cols))),
                      shape=(len(vocab), n_docs), dtype=np.float32)
    W = sp.diags(idf.astype(np.float32)) @ W
    return BM25Index(W=W.tocsr(), vocab=vocab, doc_len=doc_len,
                     idf=idf.astype(np.float32), k1=k1, b=b)
