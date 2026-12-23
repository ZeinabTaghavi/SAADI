"""S6 second loop, idea 1 (no LLM call): re-parse the stored window replies with a higher entity limit.

The published parser keeps the first max_entities (5) entities of every reply (core/validation.coerce_entity_records).
At 500-token windows this cut most replies (MuSiQue test: 1,982 of 2,128 windows at the cap). Here every stored
reply is parsed again by the same function (parse_canonicalization_response, build settings: strict anchors,
ungrounded entities kept, no linking sentence, 2 aliases, 3 descriptions) with max_entities = N, and the memory is
rebuilt from the re-parsed step rows by the loader's own fallback (_final_memory_entities_from_records with the stored
entity_memory snapshot removed: _merge_memory_entities, name-keyed, in step order). Caveat: later prompts were built from the capped memory; that cannot be replayed without calls.
Use: extract_reparsed(index_path, doc_id, N) -> v2 state dict (same format as state.extract_document)."""
import contextlib
from saadi.indexing.retrieval_methods import mbr
from saadi.core.canonicalization import parse_canonicalization_response
from v2 import state

def _reparse(rec, n):
    if not rec.raw_model_text:
        return rec
    o = parse_canonicalization_response(rec.raw_model_text, fallback_chunk_text=rec.raw_chunk_text, allow_linking_sentence=False,
                                        max_entities=n, max_aliases=2, max_desc=3, anchor_matching="strict", ungrounded_entities="keep")
    snap = dict(rec.state_snapshot or {})
    snap.pop("entity_memory", None)  # the stored snapshot holds the capped memory; rebuild it from the step entities
    snap["active_entities"] = [{"name": e.name, "aliases": list(e.aliases), "description": list(e.description)} for e in o.active_entities]
    rec.state_snapshot = snap
    return rec

@contextlib.contextmanager
def patched(n):
    orig_load, orig_mem = mbr._load_doc_records, mbr._load_final_memory_entities
    mbr._load_doc_records = lambda **kw: [_reparse(r, n) for r in orig_load(**kw)]
    mbr._load_final_memory_entities = lambda file_map, *, records, base_dir: mbr._final_memory_entities_from_records(records)
    try:
        yield
    finally:
        mbr._load_doc_records, mbr._load_final_memory_entities = orig_load, orig_mem

def fold_case(w):
    """the build's memory merges names case-insensitively (a later case variant becomes an alias of the first form);
    the loader's fallback merge does not, so fold here: canonical = earliest name, the variant's aliases and descriptions unioned"""
    R = w["records"]; groups = {}; first = {}; seen_step = {}
    for c in sorted(w["chunks"], key=lambda c: int(c["step"])):
        for n in w["links"].get(c["id"], []):
            first.setdefault(n, len(first)); seen_step.setdefault(n, int(c["step"]))
    for n in sorted(R, key=lambda n: (R[n]["name_step"], first.get(n, 10 ** 9), n)):
        groups.setdefault(n.strip().lower(), []).append(n)
    canon = {}
    for key, ns in groups.items():
        c = ns[0]; canon[c] = c
        for v in ns[1:]:
            canon[v] = c; r, rc = R[v], R[c]
            have_a = {a for a, _ in rc["aliases"]}; have_d = {d for d, _ in rc["descs"]}
            for a, st in r["aliases"]:  # the variant's own aliases (the build does not add the variant name itself)
                if a not in have_a: rc["aliases"].append([a, st]); have_a.add(a)
            for d, st in r["descs"]:
                if d not in have_d: rc["descs"].append([d, st]); have_d.add(d)
            rc["aliases"].sort(key=lambda x: x[1]); rc["descs"].sort(key=lambda x: x[1])
    for v in [n for n in R if canon[n] != n]: del R[v]
    # the build links a chunk only to active names that are memory names, so a case variant's link is dropped (kept as is)
    w["links"] = {cid: [n for n in ns if canon.get(n, n) == n] for cid, ns in w["links"].items()}
    return w

def extract_reparsed(index_path, doc_id, n):
    with patched(n):
        return fold_case(state.extract_document(index_path, doc_id, verify=False))
