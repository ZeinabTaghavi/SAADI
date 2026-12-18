"""Extract a compact, scorer-independent view of a saved SAADI state.

One gzipped JSON per document under /mnt/cache/taghavi/saadi_v2/states/<state>/.
It holds everything the v2 scorers need and nothing they must not see:

  chunks     [{id, step, text, summary_id}] in document order
  summaries  {summary_id: level-1 summary text}
  links      {chunk_id: [record names]}   (v1 rule: names of the chunk's own step row
                                           that exist in the final memory)
  records    {name: {name_step, aliases: [[alias, first_step]], descs: [[desc, first_step]]}}
  cr         {chunk_id: Contextual Retrieval context}  (real datasets, when on disk)

The frozen-records view is implied by the first_step dates: a record seen from
chunk c (step t) keeps only the aliases and descriptions first added at a step <= t.
Dates come from saadi.rebuttal.frozen_records.replay_first_added (the E2 replay,
which reproduces memory.json exactly); for a ledger profile the description cap of
the ledger is applied first (saadi.ledger.measure.apply_description_cap), exactly as
run 1b's step 4 did.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.GzipFile(tmp, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8") as h:
        json.dump(obj, h, ensure_ascii=False)
    tmp.replace(path)


def read_state(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as h:
        return json.load(h)


def extract_document(index_path: Path, doc_id: str, *, ledger=None, verify: bool = True, cr: dict | None = None) -> dict:
    from saadi.indexing.retrieval_methods.mbr import (
        _find_doc_entry,
        _load_doc_records,
        _read_index_payload,
        _resolve_cache_file_path,
        build_mbr_document_memory_index,
    )
    from saadi.rebuttal.frozen_records import _key, replay_first_added, verify_replay_matches_final_memory

    payload = _read_index_payload(index_path)
    entry = _find_doc_entry(payload, doc_id=doc_id)
    if entry is None:
        raise KeyError(f"{doc_id} not in {index_path}")
    records = _load_doc_records(index_path=index_path, index_payload=payload, doc_entry=entry, doc_id=doc_id)
    replay = replay_first_added(doc_id, records)
    if verify:
        mem_ref = (entry.get("files", {}) or {}).get("memory")
        mem_path = _resolve_cache_file_path(mem_ref, base_dir=index_path.parent)
        verify_replay_matches_final_memory(replay, json.loads(Path(mem_path).read_text()).get("entities", []))
    idx = build_mbr_document_memory_index(index_path, doc_id=doc_id)
    if ledger is not None:
        from saadi.ledger.measure import apply_description_cap

        apply_description_cap(idx, ledger)

    summary_text = {s.summary_id: s.text for s in idx.summary_pool}
    chunks = [
        {"id": c.chunk_id, "step": int(c.step), "text": c.text, "summary_id": idx.chunk_to_summary.get(c.chunk_id)}
        for c in idx.chunk_pool
    ]
    linked = sorted({n for names in idx.chunk_to_names.values() for n in names})
    recs: dict[str, dict] = {}
    for name in linked:
        key = _key(name)
        aliases = []
        for a in idx.entity_to_aliases.get(name, []):
            first = replay.alias_first.get((key, a))
            if first is None:
                raise RuntimeError(f"{doc_id}: alias {a!r} of {name!r} has no first step")
            aliases.append([a, int(first)])
        descs = []
        for d in idx.entity_to_descriptions.get(name, []):
            first = replay.desc_first.get((key, d))
            if first is None:
                raise RuntimeError(f"{doc_id}: description of {name!r} has no first step")
            descs.append([d, int(first)])
        rec = {"name_step": int(replay.name_first.get(key, -1)), "aliases": aliases, "descs": descs}
        if ledger is not None:
            e = ledger.by_name(name)
            if e is not None:
                rec["ledger_id"] = e.id
                rec["created_step"] = e.created_step
                rec["promoted_step"] = e.promoted_step
        recs[name] = rec
    out = {
        "doc_id": doc_id,
        "chunks": chunks,
        "summaries": summary_text,
        "links": {cid: list(names) for cid, names in idx.chunk_to_names.items()},
        "records": recs,
    }
    if cr is not None:
        out["cr"] = {c["id"]: cr.get(c["id"], "") for c in chunks}
        out["cr_missing"] = sum(1 for c in chunks if c["id"] not in cr)
    return out


def load_cr_contexts(path: Path) -> dict[str, dict[str, str]]:
    by_doc: dict[str, dict[str, str]] = {}
    if not path.exists():
        return by_doc
    with path.open() as h:
        for line in h:
            row = json.loads(line)
            by_doc.setdefault(str(row["doc_id"]), {})[str(row["chunk_id"])] = str(row.get("context") or "")
    return by_doc


def real_queries(saved_results: Path) -> list[dict]:
    rows = json.loads(saved_results.read_text())
    out = []
    for r in rows:
        out.append(
            {
                "query_id": str(r.get("query_id", "")),
                "doc_id": str(r["doc_id"]),
                "question": str(r.get("question", "") or ""),
                "gold": [str(x) for x in r.get("gold_chunk_ids", []) or []],
                "groups": [[str(c) for c in g] for g in (r.get("silver_chunk_groups", []) or []) if isinstance(g, list)],
                "saved_top10": [str(x) for x in r.get("retrieved_chunk_ids", [])][:10],
            }
        )
    return out


def probe_queries(personas_path: Path) -> list[dict]:
    out = []
    with personas_path.open() as h:
        for line in h:
            p = json.loads(line)
            out.append(
                {
                    "query_id": p["persona_id"],
                    "doc_id": p["book_id"],
                    "question": p["query"],
                    "gold": [p["gold_chunk_id"]],
                    "groups": [],
                    "cell": int(p["cell"]),
                    "family": p.get("family"),
                    "form1": p.get("form1"),
                    "form2": p.get("form2"),
                    "reveal_chunk_id": p.get("reveal_chunk_id"),
                }
            )
    return out


def save_document(state: str, doc: dict) -> Path:
    from .registry import state_dir

    path = state_dir(state) / f"{doc['doc_id']}.json.gz"
    _write(path, doc)
    return path


def save_queries(state: str, queries: list[dict]) -> Path:
    from .registry import state_dir

    path = state_dir(state) / "queries.json.gz"
    _write(path, queries)
    return path


def load_documents(state: str, doc_ids: list[str] | None = None) -> dict[str, dict]:
    from .registry import state_dir

    d = state_dir(state)
    paths = sorted(p for p in d.glob("*.json.gz") if p.name != "queries.json.gz")
    out = {}
    for p in paths:
        doc_id = p.name[: -len(".json.gz")]
        if doc_ids is None or doc_id in doc_ids:
            out[doc_id] = read_state(p)
    return out


def load_queries(state: str) -> list[dict]:
    from .registry import state_dir

    return read_state(state_dir(state) / "queries.json.gz")
