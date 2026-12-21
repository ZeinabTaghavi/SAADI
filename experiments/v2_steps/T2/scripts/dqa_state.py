"""Extract the DetectiveQA build into a v2 state (dqa_dev or dqa_test) and map clue paragraphs to chunks.
A chunk is gold for a question when it holds a clue paragraph (its first or last 60 characters); the chunk
holding the answer paragraph is removed from the gold set (fixed in results/v2_steps/T2/loop.md)."""
import argparse, glob, json, re
from pathlib import Path
from v2 import registry, state

NS = "llm_cache/novelhopqa/hierarchical/branching_factor_5/chunk_500/AE_5_2_3/Qwen3-30B-A3B-Instruct-2507/AEWord"
norm = lambda s: re.sub(r"\s+", " ", s).strip()

def holders(par, chunks):
    p = norm(par); keys = {p[:60], p[-60:]}
    return [c["id"] for c in chunks if any(k and k in c["_n"] for k in keys)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev"); a = ap.parse_args()
    idx = sorted(glob.glob(f"/mnt/cache/taghavi/saadi_v2/builds/detectiveqa_{a.part}/indexes/*/{NS}/index.json"))
    assert len(idx) == 1, idx
    qa = json.loads((registry.CACHE / f"dqa/qa_{a.part}.json").read_text())
    paras = json.loads((registry.CACHE / "dqa/paragraphs.json").read_text())
    st = f"dqa_{a.part}"; docs = {}
    for d in sorted({q["document_id"] for q in qa}):
        doc = state.extract_document(Path(idx[0]), d)
        state.save_document(st, doc); docs[d] = doc
        print(d, len(doc["chunks"]), "chunks", len(doc["records"]), "records", flush=True)
    out, stats = [], {"questions": 0, "no_gold": 0, "answer_in_clue_chunk": 0, "clue_chunks": 0}
    for q in qa:
        ch = [dict(c, _n=norm(c["text"])) for c in docs[q["document_id"]]["chunks"]]
        clue = sorted({c for par in q["retrieval_spans"] for c in holders(par, ch)})
        ans = set(holders(paras[q["document_id"]].get(str(q["answer_paragraph"]), ""), ch)) if q["answer_paragraph"] >= 0 else set()
        gold = [c for c in clue if c not in ans]
        stats["questions"] += 1; stats["no_gold"] += not gold; stats["answer_in_clue_chunk"] += bool(set(clue) & ans); stats["clue_chunks"] += len(gold)
        steps = {c["id"]: c["step"] for c in ch}
        out.append({"query_id": q["id"], "doc_id": q["document_id"], "question": q["question"], "question_options": q["question"] + " " + " ".join(q.get("options_text", [])),
                    "gold": gold, "groups": [], "annotation": q["annotation"], "answer_chunks": sorted(ans),
                    "answer_before_clue": bool(ans) and min(steps[c] for c in ans) < max([steps[c] for c in gold] or [-1])})
    state.save_queries(st, out)
    (registry.RESULTS / "T2" / f"{st}_state_stats.json").write_text(json.dumps(stats, indent=1)); print(stats)

if __name__ == "__main__":
    main()
