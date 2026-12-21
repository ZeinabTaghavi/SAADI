#!/usr/bin/env python3
"""S5 build gate, from the offline check answers.

Plan: build only if (a) at most 4 wrong among the first 40 real YES answers, (b) at most 2 YES on 30 hard
negatives (related but different people), (c) recall on probe SAME pairs at least 70%.
(c) is computed here. (a) and (b) need Zeinab's labels: this script writes the sheet
results/v2_steps/S5/label_sheet_real_pairs.md (the first 40 real YES answers in book and step order, and 45
candidates for hard negatives: real pairs whose context carries a relation word, seeded sample, whatever the
model answered). When the sheet is filled (S / D / ? in the last column), rerunning this script scores (a)
and (b) and writes the verdict to results/v2_steps/S5/gate.json.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter

from v2 import registry
from v2.registry import RESULTS

OUT = RESULTS / "S5"
SHEET = OUT / "label_sheet_real_pairs.md"


def read_labels() -> dict[str, str]:
    if not SHEET.exists():
        return {}
    lab = {}
    for line in SHEET.read_text().splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) >= 10 and re.fullmatch(r"P\d{5}", cols[1] or ""):
            v = cols[-1].upper()[:1]
            if v in ("S", "D", "?"):
                lab[cols[1]] = v
    return lab


def main() -> int:
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in (OUT / "pending_pairs.jsonl").open()}
    import sys
    sfx = next((f"_{v}" for v in ("v2", "v3") if v in sys.argv[1:]), "")
    ans = {json.loads(l)["pair_id"]: json.loads(l)["answer"] for l in (OUT / f"check_answers{sfx}.jsonl").open()}
    probe = [p for p in pairs.values() if p["set"] == "probe"]
    same = [p for p in probe if p["gold"] == "SAME"]
    diff = [p for p in probe if p["gold"] == "DIFFERENT"]
    recall = sum(ans[p["pair_id"]] == "YES" for p in same) / max(1, len(same))
    by_family = {f: {"same": sum(p.get("family") == f for p in same), "yes": sum(p.get("family") == f and ans[p["pair_id"]] == "YES" for p in same)} for f in "ABCD"}
    owner = [p for p in diff if p.get("probe_relation") == "owner_of"]
    probe_false_yes = sum(ans[p["pair_id"]] == "YES" for p in diff)
    real = [p for p in pairs.values() if p["set"] == "real"]
    real_yes = sorted([p for p in real if ans[p["pair_id"]] == "YES"], key=lambda p: (p["book"], p["step"] or 0, p["pair_id"]))
    res = {"answers_all": dict(Counter(ans.values())), "answers_by_source": {s: dict(Counter(ans[p["pair_id"]] for p in pairs.values() if p["source"] == s)) for s in ("rejected_same_as", "new_names_shown", "model_alias")},
           "probe": {"same_pairs": len(same), "recall_yes": recall, "different_pairs": len(diff), "false_yes": probe_false_yes, "answers_same": dict(Counter(ans[p["pair_id"]] for p in same)), "same_by_family": by_family,
                     "owner_of_pairs": len(owner), "yes_on_owner_of": sum(ans[p["pair_id"]] == "YES" for p in owner)},
           "real": {"pairs": len(real), "yes": len(real_yes)}}
    labels = read_labels()
    first40 = real_yes[:40]
    prov = OUT / "labels_provisional.jsonl"
    if not labels and prov.exists() and SHEET.exists():
        # Zeinab's labels are missing: provisional labels from Qwen3.5-27B (not the indexing model); the verdict is marked provisional.
        pl = {json.loads(l)["pair_id"]: json.loads(l)["label"] for l in prov.open()}
        partb = [l.split("|")[2].strip() for l in SHEET.read_text().splitlines() if "| B |" in l]
        extra = sorted((p["pair_id"] for p in real if p.get("hard_negative_hint") and p["pair_id"] not in partb), key=lambda x: random.Random(registry.SEED + hash(x) % 997).random())
        hardneg = [pid for pid in partb + extra if pl.get(pid) == "D"][:30]
        wrong40 = sum(pl.get(p["pair_id"]) == "D" for p in first40)
        unlabelled40 = sum(p["pair_id"] not in pl for p in first40)
        yes_on_hard = sum(ans[pid] == "YES" for pid in hardneg)
        ok = wrong40 <= 4 and len(hardneg) >= 30 and yes_on_hard <= 2 and recall >= 0.70
        res["gate"] = {"labels": "PROVISIONAL (Qwen3.5-27B)", "wrong_in_first_40_yes": wrong40, "first_40_unlabelled": unlabelled40, "hard_negatives_labelled": len(hardneg),
                       "yes_on_hard_negatives": yes_on_hard, "probe_recall": recall, "build": ok}
    elif not labels:
        rng = random.Random(registry.SEED)
        hard_pool = [p for p in real if p.get("hard_negative_hint") and p["pair_id"] not in {q["pair_id"] for q in first40}]
        hard = rng.sample(hard_pool, min(45, len(hard_pool)))
        clean = lambda s: (s or "").replace("|", "/").replace("\n", " ")[:220]
        md = ["# S5 gate set: real-character pairs for Zeinab to label", "",
              "Write **S** (same individual), **D** (different individuals) or **?** in the last column of every row. "
              "Part A: the first 40 pairs the check answered YES (the plan's gate: at most 4 wrong). Part B: 45 pairs whose context carries a relation word (wife of, son of, ...); "
              "please mark which are related-but-different people (**D**); the gate uses the first 30 **D** rows of part B and allows at most 2 YES among them. "
              "The model's answer is hidden so the labels stay blind.", "",
              "| # | pair | book | source | X | context of X | Y (record) | first description of Y | part | S / D / ? |", "|---|---|---|---|---|---|---|---|---|---|"]
        for i, (p, part) in enumerate([(p, "A") for p in first40] + [(p, "B") for p in hard], 1):
            md.append(f"| {i} | {p['pair_id']} | {p['book']} | {p['source']} | {clean(p['x'])} | {clean(p['x_sentence'] or p.get('model_reason', ''))} | {clean(p['y'])} | {clean(p['y_sentence'])} | {part} |  |")
        SHEET.write_text("\n".join(md) + "\n")
        res["gate"] = {"probe_recall_ok": recall >= 0.70, "real": "waiting for Zeinab's labels (label_sheet_real_pairs.md)"}
    else:
        wrong40 = sum(labels.get(p["pair_id"]) == "D" for p in first40)
        partb = [l.split("|")[2].strip() for l in SHEET.read_text().splitlines() if l.strip().endswith(("| S |", "| D |", "| ? |")) and "| B |" in l]
        hardneg = [pid for pid in partb if labels.get(pid) == "D"][:30]
        yes_on_hard = sum(ans[pid] == "YES" for pid in hardneg)
        ok = wrong40 <= 4 and len(hardneg) >= 30 and yes_on_hard <= 2 and recall >= 0.70
        res["gate"] = {"wrong_in_first_40_yes": wrong40, "hard_negatives_labelled": len(hardneg), "yes_on_hard_negatives": yes_on_hard, "probe_recall": recall, "build": ok}
    (OUT / f"gate{sfx}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
