"""Where every input of the v2 step run lives. Read only; nothing here writes.

Real-data states are the paper's saved v1 construction caches (the same
namespaces that saadi.rebuttal.frozen_records reproduces exactly). Probe states
are the bridge-probe builds of run 0 (published profile) and run 1b (p1b_ledger).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(os.environ.get("V2_REPO", Path(__file__).resolve().parents[4]))
CACHE = Path(os.environ.get("V2_CACHE", "/mnt/cache/taghavi/saadi_v2"))
RESULTS = Path(os.environ.get("V2_RESULTS", REPO / "results" / "v2_steps"))
SEED = int(os.environ.get("V2_SEED", "42"))

REAL_DATASETS = ("musique_32k", "qasper_64k", "novelhopqa", "loogle")
LABELS = {
    "musique_32k": "MuSiQue-32K",
    "qasper_64k": "QASPER-64K",
    "novelhopqa": "NovelHopQA",
    "loogle": "LooGLE",
    "probe_v1": "Probe (v1 state)",
    "probe_p1b": "Probe (p1b state)",
}
PAPER_HR10 = {"loogle": 96.5, "musique_32k": 77.7, "qasper_64k": 26.1, "novelhopqa": 22.0}

_NS = "llm_cache/novelhopqa/hierarchical/branching_factor_5/chunk_500/AE_5_2_3/Qwen3-30B-A3B-Instruct-2507/AEWord"


@dataclass(frozen=True)
class ProbeState:
    key: str
    index_json: Path
    ledger_dir: Path | None


PROBE_STATES = {
    "probe_v1": ProbeState(
        "probe_v1",
        REPO / "outputs/probe_bridge/novelhopqa_probe/indexes/59bb6acf00d222d8" / _NS / "index.json",
        None,
    ),
    "probe_p1b": ProbeState(
        "probe_p1b",
        REPO / "outputs/method_update/p1b_ledger/novelhopqa_probe/indexes/eb4d1079603b2760" / _NS / "index.json",
        REPO / "outputs/method_update/p1b_ledger/ledger",
    ),
}
PROBE_PERSONAS = REPO / "experiments/probe_bridge/spec/personas.jsonl"
PROBE_BOOKS = REPO / "experiments/probe_bridge/spec/books.json"
P1B_PER_PERSONA = REPO / "outputs/method_update/p1b_ledger/per_persona.jsonl"
RUN0_PER_PERSONA = REPO / "outputs/probe_bridge/per_persona.jsonl"
CR_DIR = REPO / "outputs/rebuttal/C1_contextual_retrieval"
E2B_PER_QUERY = REPO / "outputs/rebuttal/E2b_bridge_queries/per_query.parquet"


def real_spec(dataset: str):
    from saadi.rebuttal.frozen_records import DATASETS

    return DATASETS[dataset]


def real_index_json(dataset: str) -> Path:
    return REPO / real_spec(dataset).index_json


def real_saved_results(dataset: str) -> Path:
    return REPO / real_spec(dataset).saved_results_json("bm25")


def cr_contexts(dataset: str) -> Path:
    return CR_DIR / dataset / "contexts.jsonl"


def state_dir(state: str) -> Path:
    return CACHE / "states" / state


def runs_dir(step: str) -> Path:
    path = CACHE / "runs" / step
    path.mkdir(parents=True, exist_ok=True)
    return path
