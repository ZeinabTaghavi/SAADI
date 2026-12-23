"""How often the published parser's 5-entity cap cut a stored reply: for each window/chunk reply, the number of
entities parsed with no cap vs the number kept (5). Usage: cap_count.py <index.json> [--docs N]. No LLM call."""
import argparse, json, sys
from pathlib import Path
from saadi.indexing.retrieval_methods import mbr
from saadi.core.canonicalization import parse_canonicalization_response

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("index"); ap.add_argument("--label", default=""); a = ap.parse_args()
    ip = Path(a.index); payload = mbr._read_index_payload(ip)
    docs = [e.get("doc_id") for e in payload.get("documents", payload.get("docs", []))] if isinstance(payload, dict) else []
    tot = capped = names_all = names_kept = noraw = 0
    for d in docs:
        entry = mbr._find_doc_entry(payload, doc_id=d)
        for r in mbr._load_doc_records(index_path=ip, index_payload=payload, doc_entry=entry, doc_id=d):
            if not r.raw_model_text: noraw += 1; continue
            o = parse_canonicalization_response(r.raw_model_text, fallback_chunk_text=r.raw_chunk_text, allow_linking_sentence=False, max_entities=1000,
                                                max_aliases=2, max_desc=3, anchor_matching="strict", ungrounded_entities="keep")
            n = len(o.active_entities); tot += 1; capped += n > 5; names_all += n; names_kept += min(n, 5)
    r = {"label": a.label, "index": str(ip), "docs": len(docs), "replies": tot, "replies_without_raw_text": noraw, "replies_over_cap": capped,
         "share_over_cap": round(capped / max(tot, 1), 3), "entities_written": names_all, "entities_kept": names_kept}
    print(json.dumps(r))

if __name__ == "__main__":
    main()
