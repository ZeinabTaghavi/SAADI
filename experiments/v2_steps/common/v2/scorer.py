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

desc_mode (S1 variants, each its own switch):
  "concat"     the desc field is all descriptions of the record joined (the plan's first design)
  "best_item"  the desc field is the record's single best description for this query, chosen by
               its own BM25 score over the document's description pool (v1 scores each description
               as an item and keeps the max; this keeps that unit)
idf_fields (components()): the fields whose union defines df. Default: the active fields (plan);
  ("text",) gives the chunk-text idf (variant idf_text).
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
    def __init__(self, doc: dict, records: str = "live", *, links_override: dict | None = None, desc_mode: str = "concat"):
        if records not in ("live", "frozen", "none"):
            raise ValueError(records)
        if desc_mode not in ("concat", "best_item"):
            raise ValueError(desc_mode)
        self.desc_mode = desc_mode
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
        # description items, concatenated record by record in first-step order (best_item mode)
        self.item_tf: list[Counter] = []
        self.rec_items: dict[str, tuple[int, list[int]]] = {}  # name -> (offset, steps)
        self.pair_last_item: list[int] = []  # global index of the last allowed item of the pair's record, -1 if none
        for i, c in enumerate(chunks):
            names = [n for n in (links.get(c["id"], []) if records != "none" else []) if n in recs]
            if not names:
                self.pair_chunk.append(i)
                self.pair_rec.append(None)
                self.ptf["name"].append(Counter())
                self.ptf["desc"].append(Counter())
                self.pair_last_item.append(-1)
                continue
            for name in names:
                r = recs[name]
                if name not in self.rec_items:
                    items = sorted(r["descs"], key=lambda ds: ds[1])
                    self.rec_items[name] = (len(self.item_tf), [st for _, st in items])
                    self.item_tf.extend(Counter(tokenize(d)) for d, _ in items)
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
                off, steps = self.rec_items[name]
                n_allowed = sum(1 for st in steps if st <= cut)
                self.pair_last_item.append(off + n_allowed - 1 if n_allowed else -1)
        self.pair_chunk_arr = np.array(self.pair_chunk, dtype=int)
        # link strength (S1b): is the record named in the chunk text, or only linked?
        self.rec_name_sets: dict[str, list[frozenset]] = {}
        for name, r in recs.items():
            forms = [name, *[a for a, _ in r.get("aliases", [])]]
            self.rec_name_sets[name] = [fs for fs in (frozenset(tokenize(f)) for f in forms) if fs]
        named = []
        for i, rec in zip(self.pair_chunk, self.pair_rec):
            if rec is None:
                named.append(False)
                continue
            words = self.ctf["text"][i]
            named.append(any(all(t in words for t in fs) for fs in self.rec_name_sets.get(rec, [])))
        self.pair_named = np.array(named, dtype=bool)
        self.pair_has_rec = np.array([r is not None for r in self.pair_rec], dtype=bool)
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

        # description items (best_item mode)
        self.pair_last_item_arr = np.array(self.pair_last_item, dtype=int)
        self.item_len = np.array([sum(c.values()) for c in self.item_tf], dtype=float)
        nz = self.item_len[self.item_len > 0]
        self.item_B = 1.0 - B + B * self.item_len / (float(nz.mean()) if nz.size else 1.0)
        self.item_inv = _invert(self.item_tf)
        self.n_items = len(self.item_tf)
        self.rec_segments = [(off, len(steps)) for off, steps in self.rec_items.values() if steps]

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

    def best_items(self, qterms: dict[str, float]) -> np.ndarray:
        """Per pair: global index of the best allowed description item (-1: none), by item BM25."""
        sc = np.zeros(self.n_items)
        for t, qw in qterms.items():
            hit = self.item_inv.get(t)
            if hit is None:
                continue
            rows, tf = hit
            d = rows.size
            idf = math.log(1 + (self.n_items - d + 0.5) / (d + 0.5))
            sc[rows] += qw * idf * (K1 + 1) * tf / (tf + K1 * self.item_B[rows])
        # running argmax inside each record's segment (items in first-step order)
        best_upto = np.full(self.n_items, -1, dtype=int)
        for off, n in self.rec_segments:
            seg = sc[off : off + n]
            # index of the first maximum up to position j
            arg = np.zeros(n, dtype=int)
            cur = 0
            for j in range(1, n):
                if seg[j] > seg[cur]:
                    cur = j
                arg[j] = cur
            best_upto[off : off + n] = off + arg
        last = self.pair_last_item_arr
        return np.where(last >= 0, best_upto[np.maximum(last, 0)], -1)

    def components(self, qterms: dict[str, float], fields: tuple[str, ...], idf_fields: tuple[str, ...] | None = None) -> "QueryComponents":
        """Per-field matrices of tf/B on pair rows for the query terms (weights = query term weights)."""
        terms = list(qterms)
        U = len(terms)
        X = {}
        for f in fields:
            if f == "desc" and self.desc_mode == "best_item":
                chosen = self.best_items(qterms)
                M = np.zeros((self.n_pairs, U))
                ok = chosen >= 0
                for j, t in enumerate(terms):
                    hit = self.item_inv.get(t)
                    if hit is None:
                        continue
                    tf_item = np.zeros(self.n_items)
                    tf_item[hit[0]] = hit[1]
                    M[ok, j] = tf_item[chosen[ok]] / self.item_B[chosen[ok]]
                X[f] = M
            elif f in CHUNK_FIELDS:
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
        dff = tuple(idf_fields) if idf_fields else fields
        idf = np.array([math.log(1 + (N - (d := self.df(t, dff)) + 0.5) / (d + 0.5)) for t in terms])
        qw = np.array([qterms[t] for t in terms], dtype=float)
        return QueryComponents(self, X, idf * qw, terms)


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
    terms: list | None = None

    def chunk_scores(self, weights: dict[str, float], k1: float = K1, *, comp: bool = False, rec_scale: np.ndarray | None = None, term_mask: np.ndarray | None = None) -> np.ndarray:
        """comp: record fields score only for query words the chunk text does not match (complementary credit).
        rec_scale: per-pair multiplier of the record fields (link strength, query-adaptive memory weight)."""
        tfp = None
        text_hit = (self.X["text"] > 0) if (comp and "text" in self.X) else None
        for f, w in weights.items():
            if w == 0 or f not in self.X:
                continue
            x = self.X[f]
            if f in PAIR_FIELDS:
                if text_hit is not None:
                    x = np.where(text_hit, 0.0, x)
                if rec_scale is not None:
                    x = x * rec_scale[:, None]
            tfp = x * w if tfp is None else tfp + x * w
        if tfp is None:
            return np.zeros(self.index.n)
        sat = (k1 + 1.0) * tfp / (k1 + tfp)
        if term_mask is not None:  # per pair and query term: 0 if the term is not available at the pair's chunk step
            pair = (sat * term_mask) @ self.wid
        else:
            pair = sat @ self.wid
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
