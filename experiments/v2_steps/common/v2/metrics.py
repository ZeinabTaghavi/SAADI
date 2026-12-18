"""Per-query hits and paired comparisons from run files, restricted to a split part."""

from __future__ import annotations

from functools import lru_cache

from . import evalx, runs, splits, state
from .registry import REAL_DATASETS


@lru_cache(maxsize=None)
def queries(st: str) -> tuple:
    return tuple(state.load_queries(st))


def select(st: str, part: str = "test", cells: tuple[int, ...] | None = None, ids: frozenset | None = None) -> list[dict]:
    """Eligible queries of a state in a split part ('dev', 'test', 'all'); probe: optional cells."""
    qs = [q for q in queries(st) if evalx.eligible(q)]
    if st in REAL_DATASETS and part != "all":
        parts = splits.doc_partition(st)
        qs = [q for q in qs if parts.get(q["doc_id"]) == part]
    if cells is not None:
        qs = [q for q in qs if q.get("cell") in cells]
    if ids is not None:
        qs = [q for q in qs if q["query_id"] in ids]
    return qs


@lru_cache(maxsize=None)
def _rankings(step: str, st: str, method: str) -> dict:
    return runs.load_run(step, st, method)["rankings"]


def hits(step: str, st: str, method: str, qs: list[dict], k: int = 10) -> list[bool]:
    r = _rankings(step, st, method)
    return [evalx.hit(q, r[q["query_id"]], k) for q in qs]


def ranks(step: str, st: str, method: str, qs: list[dict]) -> list[int]:
    r = _rankings(step, st, method)
    return [evalx.gold_rank(q, r[q["query_id"]]) for q in qs]


def summary(step: str, st: str, method: str, qs: list[dict]) -> dict:
    h10 = hits(step, st, method, qs, 10)
    h5 = hits(step, st, method, qs, 5)
    rk = ranks(step, st, method, qs)
    return {"n": len(qs), "hr10": evalx.hr(h10), "hr5": evalx.hr(h5), "mrr10": evalx.mrr(rk, 10), "hits10": int(sum(h10))}


def compare(a: tuple[str, str], b: tuple[str, str], st: str, qs: list[dict], k: int = 10, unit: str | None = None) -> dict:
    """Paired difference a - b in HR@k points; documents resampled on real data, queries on the probe."""
    ha = [float(x) for x in hits(a[0], st, a[1], qs, k)]
    hb = [float(x) for x in hits(b[0], st, b[1], qs, k)]
    unit = unit or ("doc" if st in REAL_DATASETS else "query")
    docs = [q["doc_id"] for q in qs] if unit == "doc" else [q["query_id"] for q in qs]
    out = evalx.cluster_bootstrap_diff(ha, hb, docs)
    out["a"] = evalx.hr(ha)
    out["b"] = evalx.hr(hb)
    out["mcnemar"] = evalx.mcnemar_exact([bool(x) for x in ha], [bool(x) for x in hb])
    return out
