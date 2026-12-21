#!/usr/bin/env python3
"""S3, part 1: mine alias pairs from the 10 probe books (original text) with a long-context LLM.

The model is Qwen3.5-27B, not the indexing model (Qwen3-30B-A3B-Instruct-2507). Each book is cut
into windows of at most WINDOW tokens (paragraph boundaries, OVERLAP tokens of overlap); one call
per window. Raw replies go to the cache; nothing here is trusted: verify.py checks every quote.
Index-time? No: this builds an evaluation set, it never touches an index. Calls are counted anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

BOOKS = {
    "B04": "Oliver Twist", "B18": "Tess of the d'Urbervilles", "B26": "Uncle Tom's Cabin", "B27": "Mansfield Park",
    "B31": "The Adventures of Huckleberry Finn", "B34": "Emma", "B37": "Pride and Prejudice", "B43": "Wuthering Heights",
    "B44": "Jane Eyre", "B61": "Dead Souls",
}
REPO = Path(os.environ["V2_REPO"])
CACHE = Path(os.environ["V2_CACHE"]) / "S3"
BOOK_DIR = REPO / "experiments/probe_bridge/data/books"
MODEL = os.environ.get("S3_MODEL", "Qwen/Qwen3.5-27B")
WINDOW = 40000
OVERLAP = 1500
MAX_OUT = 24000
SEED = 42

PROMPT = """Below is an excerpt from the novel "{title}".

Find characters who are referred to in this excerpt by two different name forms that share no word. Examples of the kind of pair wanted: a first name and a nickname (Elizabeth / Lizzy), a surname and a title (Lord Steyne / the Marquis), a maiden name and a married name, a real name and an assumed name, or a name and a role description that picks out only this character in the book (Mr. Rochester / the master of Thornfield).

Rules:
- Both forms must be used in this excerpt to refer to the character.
- The two forms must share no word. Do not list pairs such as Mr. Darcy / Fitzwilliam Darcy.
- Do not use pronouns or descriptions that could fit many people (he, the girl, her father, the old man).
- Copy every form and every quote character for character from the excerpt, including punctuation.

For each pair give an object with these keys:
- "character": the character's usual name
- "form_a", "form_b": the two forms, exactly as written in the excerpt
- "quote_a": one exact sentence or part of a sentence (at most 40 words) from the excerpt that uses form_a for this character
- "quote_b": the same for form_b
- "link_quote": one exact passage (at most 60 words) from the excerpt that shows that form_a and form_b are the same individual; it should contain both forms
- "kind": one of "nickname", "other_name", "title", "role"

List at most 25 pairs, the most certain first. Answer with a JSON list only. If there is no such pair, answer [].

EXCERPT:
<<<
{text}
>>>"""


def windows(text: str, tok) -> list[tuple[int, int]]:
    """Character spans of windows of at most WINDOW tokens, cut at paragraph (or line) boundaries."""
    paras, pos = [], 0
    for part in text.split("\n"):
        paras.append((pos, pos + len(part) + 1))
        pos += len(part) + 1
    lens = [len(tok.encode(text[a:b], add_special_tokens=False)) for a, b in paras]
    out, i = [], 0
    while i < len(paras):
        j, n = i, 0
        while j < len(paras) and n + lens[j] <= WINDOW:
            n += lens[j]
            j += 1
        j = max(j, i + 1)
        out.append((paras[i][0], paras[j - 1][1]))
        if j >= len(paras):
            break
        k, back = j, 0  # step back OVERLAP tokens
        while k > i + 1 and back < OVERLAP:
            k -= 1
            back += lens[k]
        i = k
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--books", nargs="*", default=list(BOOKS))
    ap.add_argument("--pass2", action="store_true", help="non-thinking mode with a presence penalty (pass 1 looped in its reasoning on 34 of 60 windows)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    path = a.model_path or MODEL
    tok = AutoTokenizer.from_pretrained(path)
    jobs = []
    for b in a.books:
        text = (BOOK_DIR / b / "original.txt").read_text(encoding="utf-8")
        for w, (s, e) in enumerate(windows(text, tok)):
            msgs = [{"role": "user", "content": PROMPT.format(title=BOOKS[b], text=text[s:e])}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=not a.pass2)
            jobs.append({"book": b, "window": w, "start": s, "end": e, "prompt": prompt, "n_in": len(tok.encode(prompt, add_special_tokens=False))})
    print(f"[S3] {len(jobs)} windows over {len(a.books)} books; input tokens {sum(j['n_in'] for j in jobs)}; longest {max(j['n_in'] for j in jobs)}", flush=True)
    llm = LLM(model=path, tensor_parallel_size=a.tp, max_model_len=WINDOW + MAX_OUT + 2048, seed=SEED, gpu_memory_utilization=0.90,
              enable_prefix_caching=False, limit_mm_per_prompt={"image": 0, "video": 0})
    if a.pass2:
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=8000, seed=SEED)
    else:
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=MAX_OUT, seed=SEED)
    t0 = time.time()
    outs = llm.generate([j["prompt"] for j in jobs], sp)
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = CACHE / ("alias_raw_pass2.jsonl" if a.pass2 else "alias_raw.jsonl")
    with raw.open("w") as f:
        for j, o in zip(jobs, outs):
            r = o.outputs[0]
            f.write(json.dumps({"book": j["book"], "window": j["window"], "start": j["start"], "end": j["end"], "model": MODEL, "seed": SEED, "pass": 2 if a.pass2 else 1,
                                "n_in": j["n_in"], "n_out": len(r.token_ids), "finish": r.finish_reason, "text": r.text}) + "\n")
    print(f"[S3] {len(jobs)} calls in {time.time() - t0:.0f} s; output tokens {sum(len(o.outputs[0].token_ids) for o in outs)}; "
          f"truncated {sum(o.outputs[0].finish_reason == 'length' for o in outs)}; wrote {raw}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
