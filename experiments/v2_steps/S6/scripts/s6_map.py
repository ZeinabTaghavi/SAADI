"""S6 mapping: records extracted from 500-token windows -> the v1 100-token retrieval chunks.
Rules (fixed before any S6 number):
  * Character offsets: the build text is the v1 chunk texts joined by one space, so every v1 chunk has a known span;
    every window is located in that text (whitespace-normalized search from the previous window's end).
  * A v1 chunk is read in the window that holds its first character: its step = that window's index (so frozen
    records = records as of the end of the window that contains the chunk), its summary = that window's summary.
  * A record linked to window w is linked to the v1 chunks of w whose text holds one of the record's forms known
    at w (name or alias, titles stripped, all tokens present); if none does, to every v1 chunk of w (window link).
Writes state s6_<ds>[_check] (v2 state format; chunk ids and queries are the v1 ones) and mapping stats."""
import argparse, bisect, glob, json, re
from pathlib import Path
from v2 import registry, state, splits
from v2.scorer import tokenize
from v2.hop import form_tokens

NS = "llm_cache/novelhopqa/hierarchical/branching_factor_5/chunk_500/AE_5_2_3/Qwen3-30B-A3B-Instruct-2507/AEWord"
norm = lambda s: re.sub(r"\s+", " ", s).strip()

def locate(full, windows):
    """window spans in the normalized document text; search starts a little before the previous window's end
    (the chunker may add a space between sentence units, so a window's text can be longer than its span)."""
    spans, pos, miss = [], 0, 0
    for w in windows:
        t = norm(w); key = t.lstrip(".,;:'\"!?)]} ")[:60] or t[:60]
        back = max(0, pos - 200)
        i = full.find(key, back)
        if i < 0:
            i = full.find(key[:25], back)
        if i < 0:
            miss += 1; i = pos
        spans.append((i, i + len(t))); pos = max(pos, i + max(1, len(t) - 20))
    return spans, miss

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="test")
    ap.add_argument("--reparse", type=int, default=0, help="S6 loop 2: re-parse the stored replies with this entity limit (state s6u_<ds>)")
    a = ap.parse_args()
    if a.reparse:
        import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from s6_reparse import extract_reparsed
    for ds in ("musique_32k", "qasper_64k"):
        idx = glob.glob(f"/mnt/cache/taghavi/saadi_v2/builds/s6_{ds}_w500_{a.part}/indexes/*/{NS}/index.json")
        if len(idx) != 1:
            print(ds, "no build", idx); continue
        texts = json.loads((registry.CACHE / "s6" / ds / f"documents_{a.part}.json").read_text())
        st = ("s6u_" if a.reparse else "s6_") + ds + ("" if a.part == "test" else "_check")
        stats = {"docs": 0, "windows": 0, "v1_chunks": 0, "window_locate_misses": 0, "record_window_links": 0, "mapped_by_form": 0, "window_fallback": 0, "chunk_links": 0}
        v1 = state.load_documents(ds, sorted(texts))
        for d in sorted(texts):
            w = extract_reparsed(Path(idx[0]), d, a.reparse) if a.reparse else state.extract_document(Path(idx[0]), d)
            full = norm(texts[d])
            # v1 chunk spans in the same normalized text
            cs, pos = [], 0
            for c in v1[d]["chunks"]:
                t = norm(c["text"]); i = full.find(t[:60], max(0, pos - 200)); i = pos if i < 0 else i
                cs.append((i, i + len(t))); pos = max(pos, i + len(t) - 20)
            wspans, miss = locate(full, [x["text"] for x in w["chunks"]])
            wstarts = [s for s, _ in wspans]
            owner = [max(0, bisect.bisect_right(wstarts, s) - 1) for s, _ in cs]  # window holding the chunk's first character
            members = {k: [i for i, o in enumerate(owner) if o == k] for k in range(len(w["chunks"]))}
            chunks = []
            for i, c in enumerate(v1[d]["chunks"]):
                wc = w["chunks"][owner[i]]
                chunks.append({"id": c["id"], "step": int(wc["step"]), "text": c["text"], "summary_id": wc.get("summary_id")})
            ctoks = [set(tokenize(c["text"])) for c in v1[d]["chunks"]]
            links = {}
            for k, wc in enumerate(w["chunks"]):
                for name in w["links"].get(wc["id"], []):
                    r = w["records"].get(name)
                    if r is None:
                        continue
                    stats["record_window_links"] += 1
                    forms = [form_tokens(name)] + [form_tokens(al) for al, s in r["aliases"] if s <= wc["step"]]
                    forms = [f for f in forms if f]
                    hit = [i for i in members[k] if any(set(f) <= ctoks[i] for f in forms)]
                    if hit:
                        stats["mapped_by_form"] += 1
                    else:
                        hit = members[k]; stats["window_fallback"] += 1
                    for i in hit:
                        links.setdefault(v1[d]["chunks"][i]["id"], [])
                        if name not in links[v1[d]["chunks"][i]["id"]]:
                            links[v1[d]["chunks"][i]["id"]].append(name)
            stats["chunk_links"] += sum(len(v) for v in links.values())
            stats["docs"] += 1; stats["windows"] += len(w["chunks"]); stats["v1_chunks"] += len(chunks); stats["window_locate_misses"] += miss
            state.save_document(st, {"doc_id": d, "chunks": chunks, "summaries": w["summaries"], "links": links, "records": w["records"]})
        state.save_queries(st, [q for q in state.load_queries(ds) if q["doc_id"] in texts])
        v1links = sum(len(v) for doc in v1.values() for v in doc["links"].values())
        stats["v1_chunk_links_same_docs"] = v1links
        stats["v1_records_same_docs"] = sum(len(doc["records"]) for doc in v1.values())
        (registry.RESULTS / "S6" / f"map_stats_{st}.json").write_text(json.dumps(stats, indent=1))
        print(st, stats, flush=True)

if __name__ == "__main__":
    main()
