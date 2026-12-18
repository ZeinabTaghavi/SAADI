"""One lexical scoring engine for every v2 row: BM25F over chunk-level and record-level fields.

A chunk c is scored once per linked record r (a "pair"); the chunk keeps its best pair:

    tf'(t, c, r) = sum_f  w_f * tf_f(t, c, r) / B_f,     B_f = 1 - b + b * len_f / avglen_f
    score(q, c)  = max_r  sum_{t in q}  qw(t) * idf(t) * (k1 + 1) * tf' / (k1 + tf')

Chunk-level fields: text (chunk text), sum (level-1 summary), ctx (Contextual
Retrieval context), crtext (context + chunk text as one field = CR's standard form).
Record-level fields: name (record name + aliases), desc (descriptions).
df(t) counts a chunk when t is in any ACTIVE field of the chunk or of a linked record.
k1 = 1.5, b = 0.75 and the tokenizer are the repository's BM25 (saadi.indexing.
retriever_adapters.bm25), so text alone gives exactly the v1 text channel (Vanilla).

records view: "live" (final records), "frozen" (each pair sees only the aliases and
descriptions first added at a step <= the chunk's step), "none" (no records).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from saadi.indexing.retriever_adapters.bm25 import _tokenize

K1 = 1.5
B = 0.75
CHUNK_FIELDS = ("text", "sum", "ctx", "crtext")
PAIR_FIELDS = ("name", "desc")


def tokenize(text: str) -> list[str]:
    return _tokenize(text)


class DocIndex:
    def __init__(self, doc: dict, records: str = "live", *, links_override: dict | None = None):
        if records not in ("live", "frozen", "none"):
            raise ValueError(records)
        self.doc_id = doc["doc_id"]
        self.records_view = records
        chunks = doc["chunks"]
        self.chunk_ids = [c["id"] for c in chunks]
        self.pos = {cid: i for i, cid in enumerate(self.chunk_ids)}
        self.n = len(chunks)
        summaries = doc.get("summaries", {})
        cr = doc.get("cr") or {}
        self.has_cr = bool(cr)

        # chunk-level fields
        self.ctf: dict[str, list[Counter]] = {f: [] for f in CHUNK_FIELDS}
        for c in chunks:
            t = Counter(tokenize(c["text"]))
            s = Counter(tokenize(summaries.get(c.get("summary_id") or "", "") or ""))
            x = Counter(tokenize(cr.get(c["id"], ""))) if cr else Counter()
            self.ctf["text"].append(t)
            self.ctf["sum"].append(s)
            self.ctf["ctx"].append(x)
            self.ctf["crtext"].append(t + x)
        self.clen = {f: np.array([sum(c.values()) for c in self.ctf[f]], dtype=float) for f in CHUNK_FIELDS}

        # pairs (chunk, record); pairs of one chunk are contiguous
        recs = doc.get("records", {})
        links = links_override if links_override is not None else doc.get("links", {})
        self.pair_chunk: list[int] = []
        self.pair_rec: list[str | None] = []
        self.ptf: dict[str, list[Counter]] = {f: [] for f in PAIR_FIELDS}
        cache: dict[tuple[str, int], tuple[Counter, Counter]] = {}
        for i, c in enumerate(chunks):
            names = [n for n in (links.get(c["id"], []) if records != "none" else []) if n in recs]
            if not names:
                self.pair_chunk.append(i)
                self.pair_rec.append(None)
                self.ptf["name"].append(Counter())
                self.ptf["desc"].append(Counter())
                continue
            for name in names:
                r = recs[name]
                cut = 10**9 if records == "live" else int(c["step"])
                key = (name, cut)
                if key not in cache:
                    al = [a for a, s in r["aliases"] if s <= cut]
                    ds = [d for d, s in r["descs"] if s <= cut]
                    cache[key] = (Counter(tokenize(" ".join([name, *al]))), Counter(tokenize(" ".join(ds))))
                nf, df_ = cache[key]
                self.pair_chunk.append(i)
                self.pair_rec.append(name)
                self.ptf["name"].append(nf)
                self.ptf["desc"].append(df_)
        self.pair_chunk_arr = np.array(self.pair_chunk, dtype=int)
        self.n_pairs = len(self.pair_chunk)
        starts = np.flatnonzero(np.r_[True, self.pair_chunk_arr[1:] != self.pair_chunk_arr[:-1]])
        self.pair_starts = starts
        self.plen = {f: np.array([sum(c.values()) for c in self.ptf[f]], dtype=float) for f in PAIR_FIELDS}

        # B_f per row
        self.Bc = {}
        for f in CHUNK_FIELDS:
            nz = self.clen[f][self.clen[f] > 0]
            avg = float(nz.mean()) if nz.size else 1.0
            self.Bc[f] = 1.0 - B + B * self.clen[f] / avg
        self.Bp = {}
        for f in PAIR_FIELDS:
            nz = self.plen[f][self.plen[f] > 0]
            avg = float(nz.mean()) if nz.size else 1.0
            self.Bp[f] = 1.0 - B + B * self.plen[f] / avg

        # inverted lists: term -> (rows, tfs)
        self.inv: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for f in CHUNK_FIELDS:
            self.inv[f] = _invert(self.ctf[f])
        for f in PAIR_FIELDS:
            self.inv[f] = _invert(self.ptf[f])

    # ------------------------------------------------------------------
    def df(self, term: str, fields: tuple[str, ...]) -> int:
        chunks: set[int] = set()
        for f in fields:
            hit = self.inv[f].get(term)
            if hit is None:
                continue
            rows = hit[0]
            if f in PAIR_FIELDS:
                rows = self.pair_chunk_arr[rows]
            chunks.update(int(x) for x in rows)
        return len(chunks)

    def components(self, qterms: dict[str, float], fields: tuple[str, ...]) -> "QueryComponents":
        """Per-field matrices of tf/B on pair rows for the query terms (weights = query term weights)."""
        terms = list(qterms)
        U = len(terms)
        X = {}
        for f in fields:
            if f in CHUNK_FIELDS:
                M = np.zeros((self.n, U))
                for j, t in enumerate(terms):
                    hit = self.inv[f].get(t)
                    if hit is not None:
                        M[hit[0], j] = hit[1]
                M = M / self.Bc[f][:, None]
                X[f] = M[self.pair_chunk_arr]
            else:
                M = np.zeros((self.n_pairs, U))
                for j, t in enumerate(terms):
                    hit = self.inv[f].get(t)
                    if hit is not None:
                        M[hit[0], j] = hit[1]
                X[f] = M / self.Bp[f][:, None]
        N = self.n
        idf = np.array([math.log(1 + (N - (d := self.df(t, fields)) + 0.5) / (d + 0.5)) for t in terms])
        qw = np.array([qterms[t] for t in terms], dtype=float)
        return QueryComponents(self, X, idf * qw)


def _invert(counters: list[Counter]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rows: dict[str, list[int]] = defaultdict(list)
    tfs: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(counters):
        for t, f in c.items():
            rows[t].append(i)
            tfs[t].append(f)
    return {t: (np.array(rows[t]), np.array(tfs[t], dtype=float)) for t in rows}


@dataclass
class QueryComponents:
    index: DocIndex
    X: dict[str, np.ndarray]
    wid: np.ndarray  # idf * query-term weight

    def chunk_scores(self, weights: dict[str, float], k1: float = K1) -> np.ndarray:
        tfp = None
        for f, w in weights.items():
            if w == 0 or f not in self.X:
                continue
            tfp = self.X[f] * w if tfp is None else tfp + self.X[f] * w
        if tfp is None:
            return np.zeros(self.index.n)
        pair = ((k1 + 1.0) * tfp / (k1 + tfp)) @ self.wid
        return np.maximum.reduceat(pair, self.index.pair_starts)

    def best_pair(self, weights: dict[str, float], k1: float = K1) -> list[str | None]:
        """Record that gives each chunk its score (for diagnostics)."""
        tfp = sum(self.X[f] * w for f, w in weights.items() if w and f in self.X)
        pair = ((k1 + 1.0) * tfp / (k1 + tfp)) @ self.wid
        out = []
        idx = self.index
        ends = list(idx.pair_starts[1:]) + [idx.n_pairs]
        for s, e in zip(idx.pair_starts, ends):
            j = s + int(np.argmax(pair[s:e]))
            out.append(idx.pair_rec[j])
        return out


def query_terms(question: str) -> dict[str, float]:
    """Repository BM25 counts repeated query tokens; keep that as a term weight."""
    c = Counter(tokenize(question))
    return {t: float(n) for t, n in c.items()}


def rank(scores: np.ndarray, k: int | None = None) -> np.ndarray:
    """Indices by descending score, ties by document position (as the repo's native BM25)."""
    order = np.lexsort((np.arange(scores.size), -scores))
    return order if k is None else order[:k]


def active_fields(weights: dict[str, float]) -> tuple[str, ...]:
    return tuple(f for f, w in weights.items() if w)
