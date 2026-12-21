"""S5 merge test, step 1 (CPU): candidate identity pairs on the 7 NovelHopQA dev books from the v1 records, by the rule
fixed in results/v2_steps/S5/loop.md before any number. Writes results/v2_steps/S5/dev_pairs.jsonl (same fields as
pending_pairs.jsonl, set = "dev", state = "novelhopqa") and dev_touched.json (the touched dev questions)."""
import json, re
from collections import defaultdict
from v2 import registry, state, metrics as M
from v2.hop import STOP

OUT = registry.RESULTS / "S5"
TITLES = {"mr", "mrs", "miss", "madame", "monsieur", "mademoiselle", "sir", "lady", "lord", "captain", "doctor", "dr", "colonel", "major", "professor", "father",
          "mother", "uncle", "aunt", "master", "mistress", "king", "queen", "prince", "princess", "count", "countess", "duke", "duchess", "rev", "reverend", "general",
          "young", "old", "little", "the", "saint", "brother", "sister", "madam", "monseigneur", "bishop", "abbe", "baron", "baroness", "senor", "herr", "frau"}
WORD = re.compile(r"[A-Za-zÀ-ÿ'’-]+")

def name_tokens(s):
    """capitalised words of a name or alias, lower-cased"""
    return [w.lower().strip("'’-") for w in WORD.findall(s) if w[:1].isupper()]

def main():
    split = json.loads((registry.RESULTS / "splits/novelhopqa.json").read_text())
    books = split["dev"]; docs = state.load_documents("novelhopqa", books)
    pairs, touched_recs = [], defaultdict(set)
    for b in books:
        d = docs[b]; R = d["records"]
        step_of = {c["id"]: c["step"] for c in d["chunks"]}
        first_link = {}
        for cid, names in d["links"].items():
            for n in names:
                first_link[n] = min(first_link.get(n, 10 ** 9), step_of.get(cid, 10 ** 9))
        # distinctive tokens: in the names or aliases of at most 2 records of the book
        holders = defaultdict(set)
        for n, r in R.items():
            for form in [n] + [a for a, _ in r.get("aliases", [])]:
                for t in name_tokens(form):
                    holders[t].add(n)
        dist = {n: {t for form in [n] + [a for a, _ in r.get("aliases", [])] for t in name_tokens(form)
                    if len(t) >= 4 and t not in TITLES and t not in STOP and len(holders[t]) <= 2} for n, r in R.items()}
        seen = set()
        for a_name, toks in dist.items():
            if not toks: continue
            for b_name, rb in R.items():
                if b_name == a_name: continue
                key = tuple(sorted((a_name, b_name)))
                if key in seen: continue
                best = None
                for txt, st in list(rb.get("aliases", [])) + list(rb.get("descs", [])):
                    words = {w.lower().strip("'’-") for w in WORD.findall(txt) if w[:1].isupper()}
                    if toks & words and (best is None or int(st) < best[1]):
                        best = (txt, int(st))
                if best is None: continue
                seen.add(key)
                step = max(first_link.get(a_name, 0), best[1])
                ra = R[a_name]
                xs = sorted(ra.get("descs", []), key=lambda x: int(x[1]))
                pairs.append({"source": "dev_token_rule", "book": b, "step": step, "chunk_id": None, "x": a_name, "x_sentence": xs[0][0] if xs else "",
                              "y": b_name, "y_aliases": [a for a, _ in rb.get("aliases", [])], "y_sentence": best[0], "model_reason": None, "gold": None,
                              "set": "dev", "state": "novelhopqa", "hard_negative_hint": False})
                touched_recs[b] |= {a_name, b_name}
    for i, p in enumerate(pairs):
        p["pair_id"] = f"DV{i:05d}"
    with (OUT / "dev_pairs.jsonl").open("w") as fh:
        for p in pairs: fh.write(json.dumps(p) + "\n")
    qs = M.select("novelhopqa", "dev"); touched = []
    for q in qs:
        d = docs[q["doc_id"]]; gold = set(q["gold"]) | {c for g in q["groups"] for c in g}
        if any(n in touched_recs[q["doc_id"]] for c in gold for n in d["links"].get(c, [])):
            touched.append(q["query_id"])
    (OUT / "dev_touched.json").write_text(json.dumps({"n_questions": len(qs), "touched": touched}, indent=1))
    per_book = {b: sum(p["book"] == b for p in pairs) for b in books}
    print("candidate pairs", len(pairs), per_book, "| touched questions", len(touched), "of", len(qs))
    print("examples", [(p["x"], p["y"], p["y_sentence"][:60]) for p in pairs[:8]])

if __name__ == "__main__":
    main()
