"""Hits, hit rates and the statistics of the plan.

Hit rule = the paper's (saadi.evaluation.retrieval_metrics.evaluate_retrieval_results):
a query is a hit at k if a gold chunk is in the top k, or a whole evidence group is.
Queries with neither gold nor a group are not eligible.

Intervals: paired bootstrap, 10,000 resamples, seed 42, resampling DOCUMENTS on real
data (cluster bootstrap; the difference is the ratio of summed differences to the
number of queries in the resample), queries on the probe. Exact McNemar on the probe.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

N_BOOT = 10_000
SEED = 42


def eligible(q: dict) -> bool:
    return bool(q["gold"]) or any(q["groups"])


def hit(q: dict, ranked_ids: list[str], k: int) -> bool:
    top = set(ranked_ids[:k])
    if any(g in top for g in q["gold"]):
        return True
    return any(g and set(g) <= top for g in q["groups"])


def gold_rank(q: dict, ranked_ids: list[str]) -> int:
    """Rank at which the query becomes a hit (1-based); len+1 if never."""
    pos = {c: i + 1 for i, c in enumerate(ranked_ids)}
    n = len(ranked_ids) + 1
    best = min((pos.get(g, n) for g in q["gold"]), default=n)
    for g in q["groups"]:
        if g:
            best = min(best, max(pos.get(c, n) for c in g))
    return best


def hr(hits: list[bool]) -> float:
    return 100.0 * float(np.mean(hits)) if len(hits) else float("nan")


def mrr(ranks: list[int], cutoff: int | None = None) -> float:
    vals = [(1.0 / r) if (cutoff is None or r <= cutoff) else 0.0 for r in ranks]
    return float(np.mean(vals)) if vals else float("nan")


def cluster_bootstrap_diff(a: list[float], b: list[float], docs: list[str], *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of (a - b) in percentage points, 95% CI resampling documents."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = (a - b) * 100.0
    groups: dict[str, list[int]] = defaultdict(list)
    for i, doc in enumerate(docs):
        groups[doc].append(i)
    keys = sorted(groups)
    sums = np.array([d[groups[k]].sum() for k in keys])
    cnts = np.array([len(groups[k]) for k in keys], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return {
        "diff": float(d.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "n_queries": int(d.size),
        "n_docs": len(keys),
        "p_two_sided": float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))),
    }


def query_bootstrap_diff(a: list[float], b: list[float], *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    return cluster_bootstrap_diff(a, b, [str(i) for i in range(len(a))], n_boot=n_boot, seed=seed)


def hr_ci(hits: list[float], docs: list[str], *, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    r = cluster_bootstrap_diff(hits, [0.0] * len(hits), docs, n_boot=n_boot, seed=seed)
    return r["diff"], r["lo"], r["hi"]


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return {"n10": 0, "n01": 0, "p": 1.0}
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return {"n10": n10, "n01": n01, "p": min(1.0, 2 * p)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def fmt_diff(r: dict, bold_if_sig: bool = True) -> str:
    s = f"{r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"
    sig = r["lo"] > 0 or r["hi"] < 0
    return f"**{s}**" if (bold_if_sig and sig) else s
