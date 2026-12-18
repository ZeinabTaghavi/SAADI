"""The v1 fusion, run through the repository's own code path (no re-implementation).

score_mbr_variant_document_pools + combine_mbr_variant_chunk_scores at the published
settings (1.0, 0.5, 0.3, z-score, max aggregation), with the E2 frozen view
(saadi.rebuttal.frozen_records) and, for a ledger profile, run 1b's description cap and
stub annotations (saadi.ledger.measure). This is exactly how E2 and run 1b's step 4
scored, so S0 can check the published numbers to the hit.

Also returns, per query, the three channel score vectors (text, memory, summary) of
the live view, for the RRF control of S1.
"""

from __future__ import annotations

import json
from pathlib import Path

from saadi.rebuttal.frozen_records import PUBLISHED_SETTINGS

DEPTH = 200  # stored ranking depth; ranks beyond are reported as > DEPTH


def load_document_v1(index_path: Path, doc_id: str, *, ledger_dir: Path | None = None, verify: bool = True):
    from saadi.indexing.retrieval_methods.mbr import (
        _find_doc_entry,
        _load_doc_records,
        _read_index_payload,
        _resolve_cache_file_path,
        build_mbr_document_memory_index,
    )
    from saadi.rebuttal.frozen_records import frozen_chunk_fields, replay_first_added, verify_replay_matches_final_memory

    payload = _read_index_payload(index_path)
    entry = _find_doc_entry(payload, doc_id=doc_id)
    records = _load_doc_records(index_path=index_path, index_payload=payload, doc_entry=entry, doc_id=doc_id)
    replay = replay_first_added(doc_id, records)
    idx = build_mbr_document_memory_index(index_path, doc_id=doc_id)
    if ledger_dir is not None:
        from saadi.ledger.ledger import LedgerStore
        from saadi.ledger.measure import apply_description_cap, ledger_frozen_chunk_fields

        ledger = LedgerStore(ledger_dir).doc(doc_id)
        apply_description_cap(idx, ledger)
        frozen, _ = ledger_frozen_chunk_fields(idx, replay, ledger)
    else:
        if verify:
            mem_ref = (entry.get("files", {}) or {}).get("memory")
            mem_path = _resolve_cache_file_path(mem_ref, base_dir=index_path.parent)
            verify_replay_matches_final_memory(replay, json.loads(Path(mem_path).read_text()).get("entities", []))
        frozen = frozen_chunk_fields(idx, replay)
    return idx, frozen


def v1_query(idx, frozen, question: str, *, settings: dict | None = None, depth: int = DEPTH, channels: bool = False) -> dict:
    from saadi.indexing.retrieval_methods.mbr import MBR_VARIANT_MBR2, combine_mbr_variant_chunk_scores, score_mbr_variant_document_pools
    from saadi.rebuttal.frozen_records import _frozen_streams

    cfg = dict(PUBLISHED_SETTINGS if settings is None else settings)
    streams = score_mbr_variant_document_pools(
        idx,
        query=question,
        retriever_name="bm25",
        variant=MBR_VARIANT_MBR2,
        memory_name_weight=cfg["memory_name_weight"],
        memory_alias_weight=cfg["memory_alias_weight"],
        memory_description_weight=cfg["memory_description_weight"],
        memory_aggregation=cfg["memory_aggregation"],
    )
    views = {"live": streams, "frozen": _frozen_streams(streams, frozen, memory_aggregation=cfg["memory_aggregation"]), "no_memory": streams}
    out: dict = {"rank": {}}
    for view, st in views.items():
        res = combine_mbr_variant_chunk_scores(
            idx,
            st,
            variant=MBR_VARIANT_MBR2,
            lambda_t=cfg["lambda_t"],
            lambda_n=0.0 if view == "no_memory" else cfg["lambda_n"],
            lambda_h=cfg["lambda_h"],
            normalization_method=cfg["normalization_method"],
            memory_name_weight=cfg["memory_name_weight"],
            memory_alias_weight=cfg["memory_alias_weight"],
            memory_description_weight=cfg["memory_description_weight"],
        )
        out["rank"][view] = [r.chunk_id for r in res.ranked_chunks[:depth]]
    if channels:
        ch = {}
        for view, st in (("live", views["live"]), ("frozen", views["frozen"])):
            ch[view] = {
                cid: [rec.text_score, rec.memory_score, rec.summary_score]
                for cid, rec in st.chunk_scores.items()
            }
        out["channels"] = ch
    return out
