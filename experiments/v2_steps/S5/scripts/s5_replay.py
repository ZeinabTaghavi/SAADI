"""S5 loop, free offline replays of check designs on the saved pairs and answers (no LLM call).
Evidence rule E (idea 1, fixed before the replay): E = 1 if one sentence of the text read so far (chunks up to the
pair's step) contains a form of X and a form of Y. A form is the full name (all its tokens) or one distinctive name
token (>= 4 letters, not a stop word or a title). E = 0: no call, the pair stays pending (answer UNSURE, no mark).
Gate numbers use the same pair sets and provisional labels as s5_gate.py."""
import json, random, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, "experiments/v2_steps/S5/scripts")
from v2 import registry, state
from v2.scorer import tokenize
from v2.hop import STOP
OUT = registry.RESULTS / "S5"; SHEET = OUT / "label_sheet_real_pairs.md"
TITLES = {"mr", "mrs", "miss", "madame", "monsieur", "sir", "lady", "lord", "captain", "doctor", "dr", "colonel", "major", "professor", "father", "mother", "uncle", "aunt", "master", "mistress", "king", "queen", "prince", "princess", "count", "countess", "duke", "rev", "reverend", "general", "young", "old", "little", "the"}
SENT = re.compile(r"(?<=[.!?;])\s+")
_docs = {}
def doc(book):
    if book not in _docs: _docs[book] = state.load_documents("probe_p1b", [book])[book]
    return _docs[book]

def forms(name):
    t = [w for w in tokenize(name)]
    out = [tuple(t)] if t else []
    out += [(w,) for w in t if len(w) >= 4 and w not in STOP and w not in TITLES]
    return out

_sents = {}
def sentences(book):
    """(step, token set) per sentence, in text order, computed once per book."""
    if book not in _sents:
        _sents[book] = [(c["step"], frozenset(tokenize(s))) for c in doc(book)["chunks"] for s in SENT.split(re.sub(r"\s+", " ", c["text"]))]
    return _sents[book]

def evidence_flag(p):
    step = p.get("step")
    fx = [set(f) for f in forms(p["x"])]; fy = [set(f) for f in forms(p["y"]) + [f for a in (p.get("y_aliases") or []) for f in forms(a)]]
    if not fx or not fy: return 0
    for st_step, st in sentences(p["book"]):
        if step is not None and st_step > int(step): break
        if any(f <= st for f in fx) and any(f <= st for f in fy):
            return 1
    return 0

def gate(pairs, ans, pl):
    probe = [p for p in pairs.values() if p["set"] == "probe"]
    same = [p for p in probe if p["gold"] == "SAME"]; diff = [p for p in probe if p["gold"] == "DIFFERENT"]
    real = [p for p in pairs.values() if p["set"] == "real"]
    real_yes = sorted([p for p in real if ans[p["pair_id"]] == "YES"], key=lambda p: (p["book"], p["step"] or 0, p["pair_id"]))
    partb = [l.split("|")[2].strip() for l in SHEET.read_text().splitlines() if "| B |" in l]
    extra = sorted((p["pair_id"] for p in real if p.get("hard_negative_hint") and p["pair_id"] not in partb), key=lambda x: random.Random(registry.SEED + hash(x) % 997).random())
    hardneg = [pid for pid in partb + extra if pl.get(pid) == "D"][:30]
    return {"probe_recall_all": round(sum(ans[p["pair_id"]] == "YES" for p in same) / len(same), 3),
            "probe_false_yes": sum(ans[p["pair_id"]] == "YES" for p in diff),
            "wrong_in_first_40_yes": sum(pl.get(p["pair_id"]) == "D" for p in real_yes[:40]), "real_yes": len(real_yes),
            "real_yes_precision_all_labelled": round(sum(pl.get(p["pair_id"]) == "S" for p in real_yes) / max(1, sum(p["pair_id"] in pl and pl[p["pair_id"]] in "SD" for p in real_yes)), 3),
            "yes_on_hard_negatives": sum(ans[pid] == "YES" for pid in hardneg), "hard_negatives": len(hardneg)}

def main():
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in (OUT / "pending_pairs.jsonl").open()}
    v2 = {json.loads(l)["pair_id"]: json.loads(l)["answer"] for l in (OUT / "check_answers_v2.jsonl").open()}
    pl = {json.loads(l)["pair_id"]: json.loads(l)["label"] for l in (OUT / "labels_provisional.jsonl").open()}
    E = {pid: evidence_flag(p) for pid, p in pairs.items()}
    same = [p for p in pairs.values() if p["set"] == "probe" and p["gold"] == "SAME"]
    real = [p for p in pairs.values() if p["set"] == "real"]
    res = {"E_rate": {"probe_same": round(sum(E[p["pair_id"]] for p in same) / len(same), 3), "real": round(sum(E[p["pair_id"]] for p in real) / len(real), 3),
                      "real_labelled_S": Counter(E[p["pair_id"]] for p in real if pl.get(p["pair_id"]) == "S"), "real_labelled_D": Counter(E[p["pair_id"]] for p in real if pl.get(p["pair_id"]) == "D")}}
    res["v2"] = gate(pairs, v2, pl)
    v2e = {pid: (a if E[pid] else "UNSURE") for pid, a in v2.items()}
    res["v2_E"] = gate(pairs, v2e, pl)
    e1 = [p for p in same if E[p["pair_id"]]]; e0 = [p for p in same if not E[p["pair_id"]]]
    res["v2_E"].update({"probe_same_E1": len(e1), "recall_on_E1": round(sum(v2[p["pair_id"]] == "YES" for p in e1) / max(1, len(e1)), 3),
                        "no_on_E0_before": sum(v2[p["pair_id"]] == "NO" for p in e0), "no_on_E0_after": 0, "calls": sum(E.values()), "calls_before": len(v2)})
    print(json.dumps(res, indent=1, default=str))
    (OUT / "replay.json").write_text(json.dumps(res, indent=1, default=str))

if __name__ == "__main__":
    main()
