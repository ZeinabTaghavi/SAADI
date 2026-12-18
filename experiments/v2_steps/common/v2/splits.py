"""Dev/test split by document with a seeded hash (plan, "Dev and test split").

MuSiQue-32K, QASPER-64K, LooGLE: documents are ordered by sha256("saadi_v2|<dataset>|<doc_id>|<seed>")
and the first round(0.3 * n) are dev, the rest test. Ordering by the hash (instead
of thresholding it) gives exactly 30% dev, which matters with 28 QASPER groups.
NovelHopQA: dev is the 8 books outside the probe, test the 10 probe books.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .registry import PROBE_BOOKS, RESULTS, SEED

DEV_SHARE = 0.30


def _hash(dataset: str, doc_id: str, seed: int) -> str:
    return hashlib.sha256(f"saadi_v2|{dataset}|{doc_id}|{seed}".encode()).hexdigest()


def probe_books() -> list[str]:
    return [b["doc_id"] for b in json.loads(Path(PROBE_BOOKS).read_text())["selected"]]


def make_split(dataset: str, doc_ids: list[str], *, seed: int = SEED) -> dict:
    docs = sorted(set(doc_ids))
    if dataset == "novelhopqa":
        probe = set(probe_books())
        test = [d for d in docs if d in probe]
        dev = [d for d in docs if d not in probe]
        rule = "NovelHopQA: dev = the 8 books outside the bridge probe, test = the 10 probe books"
    else:
        ordered = sorted(docs, key=lambda d: _hash(dataset, d, seed))
        n_dev = round(DEV_SHARE * len(docs))
        dev, test = sorted(ordered[:n_dev]), sorted(ordered[n_dev:])
        rule = f"sha256('saadi_v2|{dataset}|<doc_id>|{seed}') ascending; first round(0.30 * n) documents are dev"
    return {"dataset": dataset, "seed": seed, "rule": rule, "n_docs": len(docs), "dev": dev, "test": test}


def split_path(dataset: str) -> Path:
    return RESULTS / "splits" / f"{dataset}.json"


def load_split(dataset: str) -> dict:
    return json.loads(split_path(dataset).read_text())


def doc_partition(dataset: str) -> dict[str, str]:
    s = load_split(dataset)
    return {**{d: "dev" for d in s["dev"]}, **{d: "test" for d in s["test"]}}
