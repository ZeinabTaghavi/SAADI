#!/usr/bin/env python3
"""S3 part 3, and provisional labels for the hand check (Qwen3.5-27B, not the indexing model).

gen   (GPU) a) for each verified alias pair and direction, up to K chunks of the NovelHopQA state (probe books)
            that contain form A and not form B; the sentence with form A is given to the LLM, which writes one
            question answerable from it that uses form A exactly (it never sees form B);
            b) a provisional YES/NO label for every verified alias pair (same individual?), from the link quote.
build (CPU) keep a question only if it contains form A; swap form A -> form B by code; gold = that chunk; keep
            only if form B is absent from the gold chunk. Items go to results/v2_steps/S3/alias_swap_items_part3.jsonl
            with origin "part3"; provisional labels to results/v2_steps/S3/alias_labels_provisional.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_aliases import BOOKS  # noqa: E402
from s3 import OUT, CACHE, chunk_index, core, find_seq, form_regex, words  # noqa: E402

K = 3
SEED = 42
Q_PROMPT = """Here is one sentence from the novel "{title}":

"{sentence}"

Write one question about a fact stated in this sentence. The question must:
- contain the name "{form}" exactly as written here,
- be answerable from this sentence alone,
- use your own words for everything except the name (do not copy a long phrase from the sentence).
Answer with the question only."""
L_PROMPT = """In the novel "{title}", do the two names "{a}" and "{b}" refer to the same individual (one person called by two names), and not to two related or different people?
Evidence from the book: "{quote}"
Answer YES or NO only."""


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if s.strip()]


def plan_questions():
    from v2 import state

    pairs = [json.loads(l) for l in (OUT / "alias_table.jsonl").open()]
    pairs = [p for p in pairs if not p["checks_failed"]]
    docs = state.load_documents("novelhopqa", sorted({p["book"] for p in pairs}))
    rng = random.Random(SEED)
    jobs = []
    for p in pairs:
        doc = docs.get(p["book"])
        if doc is None:
            continue
        for a, b in ((p["form_a"], p["form_b"]), (p["form_b"], p["form_a"])):
            ca, cb = core(a), core(b)
            rx = form_regex(words(a))
            cands = []
            for c in doc["chunks"]:
                w = words(c["text"])
                if find_seq(w, ca) < 0 or find_seq(w, cb) >= 0:
                    continue
                for s in sentences(c["text"]):
                    if rx.search(s) and 8 <= len(s.split()) <= 60:
                        cands.append((c["id"], s, rx.search(s).group(0)))
                        break
            for cid, s, form_seen in rng.sample(cands, min(K, len(cands))):
                jobs.append({"pair_id": p["pair_id"], "book": p["book"], "kind": p["kind"], "from_form": a, "to_form": b, "form_in_text": form_seen, "chunk_id": cid, "sentence": s})
    return pairs, jobs


def cmd_gen(a) -> int:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pairs, jobs = plan_questions()
    tok = AutoTokenizer.from_pretrained(a.model_path)
    chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    qp = [chat(Q_PROMPT.format(title=BOOKS[j["book"]], sentence=j["sentence"], form=j["form_in_text"])) for j in jobs]
    lp = [chat(L_PROMPT.format(title=BOOKS[p["book"]], a=p["form_a"], b=p["form_b"], quote=p["link_quote"])) for p in pairs]
    llm = LLM(model=a.model_path, tensor_parallel_size=a.tp, max_model_len=8192, seed=SEED, gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.generate(qp + lp, SamplingParams(temperature=0.0, max_tokens=96, seed=SEED))
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "part3_raw.jsonl").open("w") as fh:
        for j, o in zip(jobs, outs[: len(jobs)]):
            fh.write(json.dumps({**j, "question": o.outputs[0].text.strip()}) + "\n")
    with (OUT / "alias_labels_provisional.jsonl").open("w") as fh:
        for p, o in zip(pairs, outs[len(jobs) :]):
            t = o.outputs[0].text.strip().upper()
            fh.write(json.dumps({"pair_id": p["pair_id"], "label": "YES" if t.startswith("YES") else ("NO" if t.startswith("NO") else "UNPARSED"), "model": "Qwen/Qwen3.5-27B", "provisional": True}) + "\n")
    print(f"[S3 part3] {len(jobs)} question calls, {len(pairs)} label calls", flush=True)
    return 0


def cmd_build(_a) -> int:
    from collections import Counter

    from v2 import state

    raw = [json.loads(l) for l in (CACHE / "part3_raw.jsonl").open()]
    alias = {json.loads(l)["pair_id"]: json.loads(l) for l in (OUT / "alias_table.jsonl").open() if not json.loads(l)["checks_failed"]}
    docs = state.load_documents("novelhopqa", sorted({r["book"] for r in raw}))
    cw = {d: {c["id"]: words(c["text"]) for c in doc["chunks"]} for d, doc in docs.items()}
    streams = {}
    for d, doc in docs.items():
        ws, ci = [], []
        for c in doc["chunks"]:
            w = words(c["text"])
            ws += w
            ci += [chunk_index(c["id"])] * len(w)
        streams[d] = (ws, ci)
    items, why = [], Counter()
    for r in raw:
        q = r["question"].strip().strip('"').split("\n")[0]
        m = form_regex(words(r["form_in_text"])).search(q) or form_regex(core(r["from_form"])).search(q)
        if not m or not q.endswith("?"):
            why["no_form_or_not_a_question"] += 1
            continue
        if find_seq(cw[r["book"]][r["chunk_id"]], core(r["to_form"])) >= 0:
            why["new_form_in_gold"] += 1
            continue
        swapped = q[: m.start()] + r["to_form"] + q[m.end() :]
        gi = chunk_index(r["chunk_id"])
        ws, ci = streams[r["book"]]
        lp = find_seq(ws, words(alias[r["pair_id"]]["link_quote"]))
        lc = ci[lp] if lp >= 0 else None
        where = "unknown" if lc is None else ("before" if lc < gi else ("after" if lc > gi else "inside"))
        both = [chunk_index(c) for c, w in cw[r["book"]].items() if find_seq(w, core(r["from_form"])) >= 0 and find_seq(w, core(r["to_form"])) >= 0]
        items.append({"item_id": hashlib.sha1(f"p3|{r['chunk_id']}|{r['pair_id']}|{r['from_form']}".encode()).hexdigest()[:12], "origin": "part3",
                      "query_id": f"p3:{r['chunk_id']}:{r['pair_id']}", "doc_id": r["book"], "pair_id": r["pair_id"], "kind": r["kind"],
                      "from_form": r["from_form"], "to_form": r["to_form"], "matched": m.group(0), "original": q, "swapped": swapped,
                      "gold": [r["chunk_id"]], "groups": [], "gold_chunk_idx": [gi], "link_chunk": lc, "link_position": where,
                      "first_cooccurrence_chunk": min(both) if both else None, "cooccurrence_before_gold": bool(both) and min(both) < gi, "source_sentence": r["sentence"]})
        why["kept"] += 1
    with (OUT / "alias_swap_items_part3.jsonl").open("w") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {"generated": len(raw), "reasons": dict(why), "items": len(items), "pairs": len({i["pair_id"] for i in items}), "link_position": dict(Counter(i["link_position"] for i in items))}
    (OUT / "items_part3_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"[S3 part3] {json.dumps(stats)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--model-path", required=True); g.add_argument("--tp", type=int, default=4)
    sub.add_parser("build")
    a = ap.parse_args()
    return {"gen": cmd_gen, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
