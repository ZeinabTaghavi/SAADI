#!/usr/bin/env python3
"""S5 offline check: the identity question on the pending pairs, with the indexing model.

Same model and decoding as the build (Qwen3-30B-A3B-Instruct-2507, temperature 0, seed 42). One call per
chunk with at most 3 pairs, as the build would make it (plan, S5 part 3). Writes raw replies to the cache
and the parsed answers to results/v2_steps/S5/check_answers.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(os.environ["V2_REPO"])
OUT = REPO / "results/v2_steps/S5"
CACHE = Path(os.environ["V2_CACHE"]) / "S5"
SEED = 42
MAX_PER_CALL = 3

SYSTEM = "You decide whether two names in a novel refer to the same individual. Answer only from the text you are given."

# Check v2 (21 Dec, written after v1 failed the probe-recall gate and before any v2 number): one pair per call, and
# the passage where the pending link arose is shown (v1 showed only each record's first description).
PROMPT_V2 = """Book: {book}

Passage:
"{passage}"

X = "{x}" — {xs}
Y = "{y}"{ya} — {ys}

Using the passage and the descriptions, are X and Y two names for the same individual? Answer NO if they are two related individuals (for example a wife and her husband, a father and his son, a house and its owner).

Answer with one word: YES, NO or UNSURE."""


def build_calls_v2(pairs: list[dict], version: str = "v2") -> list[dict]:
    from s5_evidence import evidence, evidence_v3
    if version == "v3":
        evidence = evidence_v3  # noqa: F811  (check v3: causal co-mention sentences first; prompt unchanged)

    calls = []
    for p in pairs:
        user = PROMPT_V2.format(book=BOOKS.get(p["book"], p["book"]), passage=ctx(evidence(p), 700), x=p["x"], xs=ctx(p["x_sentence"]), y=p["y"],
                                ya=f" (also called {', '.join(p['y_aliases'][:4])})" if p["y_aliases"] else "", ys=ctx(p["y_sentence"]))
        calls.append({"book": p["book"], "key": p["chunk_id"] or f"alias:{p['y']}", "pair_ids": [p["pair_id"]], "user": user})
    return calls


def parse_v2(text: str) -> str:
    m = re.search(r"\b(YES|NO|UNSURE)\b", text.upper())
    return m.group(1) if m else "UNPARSED"
PROMPT = """Book: {book}

For each numbered pair, decide whether X and Y are the same individual (one person, place or thing called by two names), not two related individuals (for example a wife and her husband, a father and his son, a house and its owner).

{pairs}

Answer with one line per pair, in this form and nothing else:
1: YES | NO | UNSURE
"""
PAIR = """{n}. X = "{x}" — {xs}
   Y = "{y}"{ya} — {ys}"""
BOOKS = {"B04": "Oliver Twist", "B18": "Tess of the d'Urbervilles", "B26": "Uncle Tom's Cabin", "B27": "Mansfield Park", "B31": "The Adventures of Huckleberry Finn",
         "B34": "Emma", "B37": "Pride and Prejudice", "B43": "Wuthering Heights", "B44": "Jane Eyre", "B61": "Dead Souls",
         # NovelHopQA dev books (S5 merge test)
         "B05": "The Idiot", "B12": "Great Expectations", "B15": "Crime and Punishment", "B24": "Anne of Green Gables", "B42": "Les Misérables",
         "B54": "Middlemarch", "B62": "Anna Karenina"}


def ctx(s: str, n: int = 300) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return (s[:n] + "…") if len(s) > n else (s or "(no context)")


def build_calls(pairs: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for p in pairs:
        by[(p["book"], p["chunk_id"] or f"alias:{p['y']}")].append(p)
    calls = []
    for (book, key), ps in sorted(by.items()):
        for i in range(0, len(ps), MAX_PER_CALL):
            grp = ps[i : i + MAX_PER_CALL]
            body = "\n".join(PAIR.format(n=j + 1, x=p["x"], xs=ctx(p["x_sentence"]), y=p["y"], ya=f" (also called {', '.join(p['y_aliases'][:4])})" if p["y_aliases"] else "", ys=ctx(p["y_sentence"])) for j, p in enumerate(grp))
            calls.append({"book": book, "key": key, "pair_ids": [p["pair_id"] for p in grp], "user": PROMPT.format(book=BOOKS.get(book, book), pairs=body)})
    return calls


def parse(text: str, n: int) -> list[str]:
    out = ["UNPARSED"] * n
    for m in re.finditer(r"^\s*(\d+)\s*[:.)]\s*(YES|NO|UNSURE)\b", text, re.M | re.I):
        k = int(m.group(1)) - 1
        if 0 <= k < n:
            out[k] = m.group(2).upper()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--version", default="v1", choices=("v1", "v2", "v3"))
    ap.add_argument("--pairs", default="pending_pairs.jsonl", help="pair file in results/v2_steps/S5 (dev_pairs.jsonl for the merge test)")
    a = ap.parse_args()
    sfx = ("" if a.version == "v1" else f"_{a.version}") + ("" if a.pairs == "pending_pairs.jsonl" else "_" + a.pairs.split("_")[0])
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pairs = [json.loads(l) for l in (OUT / a.pairs).open()]
    calls = build_calls(pairs) if a.version == "v1" else build_calls_v2(pairs, a.version)
    tok = AutoTokenizer.from_pretrained(a.model_path)
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": c["user"]}], tokenize=False, add_generation_prompt=True) for c in calls]
    n_in = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    print(f"[S5] {len(pairs)} pairs in {len(calls)} calls; input tokens {sum(n_in)}", flush=True)
    llm = LLM(model=a.model_path, tensor_parallel_size=a.tp, max_model_len=8192, seed=SEED, gpu_memory_utilization=0.90)
    sp = SamplingParams(temperature=0.0, max_tokens=64, seed=SEED)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    CACHE.mkdir(parents=True, exist_ok=True)
    ans = {}
    n_out = 0
    with (CACHE / f"check_raw{sfx}.jsonl").open("w") as fh:
        for c, o, ni in zip(calls, outs, n_in):
            t = o.outputs[0].text
            n_out += len(o.outputs[0].token_ids)
            fh.write(json.dumps({**c, "reply": t, "n_in": ni, "n_out": len(o.outputs[0].token_ids)}) + "\n")
            for pid, v in zip(c["pair_ids"], parse(t, len(c["pair_ids"])) if a.version == "v1" else [parse_v2(t)]):
                ans[pid] = v
    with (OUT / f"check_answers{sfx}.jsonl").open("w") as fh:
        for p in pairs:
            fh.write(json.dumps({"pair_id": p["pair_id"], "answer": ans.get(p["pair_id"], "UNPARSED")}) + "\n")
    print(f"[S5] {len(calls)} calls in {time.time() - t0:.0f} s; input {sum(n_in)}, output {n_out} tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
