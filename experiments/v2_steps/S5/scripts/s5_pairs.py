#!/usr/bin/env python3
"""S5, before the build (free): pending identity pairs from the saved run 1b ledger logs.

Three sources, as the plan's S5 parts 1, 2 and 4 define them:
  rejected_same_as  the model said SAME AS, the p1b rule rejected it only for "no shared token or sentence"
  new_names_shown   a NEW record whose own descriptions or aliases (at its creation step) contain the name
                    or an alias of a record shown in that prompt
  model_alias       an alias the model wrote that shares no token with the record's name (plan: the model's
                    own aliases also go through the check; e.g. "Oliver Twist" carrying "The Artful Dodger")
Probe pairs get a gold label from the persona spec (form 1 and form 2 of one persona: SAME; a persona form
against any other record: DIFFERENT). Real-character pairs need Zeinab's labels: a sheet of candidates is
written with the likely hard negatives (relation words in the sentence: wife of, son of, ...) marked.
Outputs: results/v2_steps/S5/pending_pairs.jsonl (the labelling sheet is written by s5_gate.py after the check)
"""

from __future__ import annotations

import glob
import json
import random
import re
from collections import Counter

from v2 import registry, state
from v2.registry import RESULTS

OUT = RESULTS / "S5"
LEDGER = registry.REPO / "outputs/method_update/p1b_ledger/ledger"
RELATION = re.compile(r"\b(wife|husband|son|daughter|father|mother|brother|sister|uncle|aunt|niece|nephew|cousin|friend|servant|maid|master|mistress|lover|suitor|widow|child|children|grandson|granddaughter|grandfather|grandmother|in-law)\b", re.I)


def toks(s: str) -> set[str]:
    from v2.hop import STOP, TITLES

    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP and t not in TITLES and len(t) > 1}


def persona_forms() -> dict:
    """book -> {form token set (frozenset) -> persona id}"""
    out: dict = {}
    for l in open(registry.P1B_PER_PERSONA):
        p = json.loads(l)
        for f in ("form1", "form2"):
            if p.get(f):
                out.setdefault(p["book_id"], {})[frozenset(toks(p[f]))] = p["persona_id"]
    return out


FAMILY = {json.loads(l)["persona_id"]: json.loads(l).get("family") for l in open(registry.PROBE_PERSONAS)}


def persona_of(book: str, name: str, pf: dict) -> str | None:
    t = toks(name)
    for k, pid in pf.get(book, {}).items():
        if k and k <= t:
            return pid
    return None


def first_desc(doc: dict, name: str) -> str:
    r = doc["records"].get(name)
    if not r or not r.get("descs"):
        return ""
    return sorted(r["descs"], key=lambda d: d[1])[0][0]


def main() -> int:
    pf = persona_forms()
    pairs: list[dict] = []
    for f in sorted(glob.glob(str(LEDGER / "*" / "events.jsonl"))):
        book = f.split("/")[-2]
        led = json.load(open(LEDGER / book / "ledger.json"))
        ent = {e["id"]: e for e in led["entries"]}
        doc = state.read_state(registry.state_dir("probe_p1b") / f"{book}.json.gz")
        for line in open(f):
            e = json.loads(line)
            sent_of = {c["text"]: c.get("sentence", "") for c in e.get("candidates", [])}
            shown = [ent[i] for i in e["p1b"].get("shown_ids", []) if i in ent]
            for d in e["decisions"]:
                if d.get("acceptance") == "no_shared_token_or_sentence" and d.get("rejected_target_id") in ent:
                    t = ent[d["rejected_target_id"]]
                    pairs.append({"source": "rejected_same_as", "book": book, "step": e["step"], "chunk_id": e["chunk_id"], "x": d["candidate"], "x_sentence": sent_of.get(d["candidate"], ""),
                                  "y": t["name"], "y_aliases": t["aliases"][:6], "y_sentence": first_desc(doc, t["name"]), "model_reason": d.get("reason", "")})
            for ne in e.get("new_entries", []):
                if ne["kind"] != "record":
                    continue
                r = doc["records"].get(ne["name"], {})
                texts = [x for x, s in r.get("descs", []) if s == e["step"]] + [a for a, s in r.get("aliases", []) if s == e["step"]]
                blob = " ".join(texts)
                bt = toks(blob)
                for s in shown:
                    if s["name"] == ne["name"]:
                        continue
                    for form in [s["name"], *s["aliases"]]:
                        ft = toks(form)
                        if ft and ft <= bt and re.search(r"\b" + re.escape(form.split()[-1]) + r"\b", blob, re.I):
                            pairs.append({"source": "new_names_shown", "book": book, "step": e["step"], "chunk_id": e["chunk_id"], "x": ne["name"], "x_sentence": blob[:400],
                                          "y": s["name"], "y_aliases": s["aliases"][:6], "y_sentence": first_desc(doc, s["name"]), "matched_form": form})
                            break
        for en in led["entries"]:
            if en["kind"] != "record":
                continue
            nt = toks(en["name"])
            for a in en["aliases"]:
                at = toks(a)
                if at and nt and not (at & nt):
                    pairs.append({"source": "model_alias", "book": book, "step": en["alias_steps"].get(a), "chunk_id": None, "x": a, "x_sentence": "",
                                  "y": en["name"], "y_aliases": [x for x in en["aliases"] if x != a][:6], "y_sentence": first_desc(doc, en["name"])})
    # dedupe and label probe pairs
    seen, uniq = set(), []
    for p in pairs:
        k = (p["book"], p["source"], p["x"].lower(), p["y"].lower())
        if k in seen:
            continue
        seen.add(k)
        px, py = persona_of(p["book"], p["x"], pf), persona_of(p["book"], p["y"], pf)
        if px or py:
            p["gold"] = "SAME" if (px and px == py) else "DIFFERENT"
            p["set"] = "probe"
            p["family"] = FAMILY.get(px or py)
            if p["gold"] == "SAME" and FAMILY.get(px) == "D":
                # family D links a person to the boat they own ("Where was Zubayrid's boat?"): two entities, not one.
                # Fixed 21 Dec: these pairs were labelled SAME before; for an identity check they are related-but-different.
                p["gold"] = "DIFFERENT"
                p["probe_relation"] = "owner_of"
        else:
            p["gold"] = None
            p["set"] = "real"
            p["hard_negative_hint"] = bool(RELATION.search(p["x_sentence"] + " " + p.get("model_reason", "")))
        uniq.append(p)
    for i, p in enumerate(uniq):
        p["pair_id"] = f"P{i:05d}"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pending_pairs.jsonl").open("w") as fh:
        for p in uniq:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {"pairs": len(uniq), "by_source": dict(Counter(p["source"] for p in uniq)), "by_set": dict(Counter(p["set"] for p in uniq)),
             "probe_gold": dict(Counter(p["gold"] for p in uniq if p["set"] == "probe")), "real_hard_hint": sum(p.get("hard_negative_hint", False) for p in uniq)}
    (OUT / "pending_pairs_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
