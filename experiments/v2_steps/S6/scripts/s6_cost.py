"""S6 cost model: index-time LLM cost of v1 (100-word windows), S6 (500-word windows) and Contextual Retrieval, per test
document set of MuSiQue-32K and QASPER-64K.
Sources (all measured unless marked):
  S6: the token ledger written by the build (SAADI_USAGE_LOG): calls, prompt, cached and output tokens per request.
  v1: calls = rows of steps_index.jsonl (one per chunk) + summary calls (rows of L_1, L_2, ...); output tokens = the
      saved raw replies and summaries, tokenized (exact); input tokens are MODELLED (the v1 builds kept no token ledger):
      chunk call = S6's measured prompt overhead of a chunk call (prompt tokens minus the window's own tokens) plus the v1
      chunk's tokens; summary call = S6's measured mean prompt of a summary call.
  The ledger's "kind" (hash of the prompt's opening) separates chunk calls (the kind with as many calls as windows) from
  summary calls.
  CR: the C1 contexts.jsonl ledger (prompt, cached, generated tokens per chunk call).
Prices are relative units: uncached input 1, cached input 0.1, output 4 (ratios of common API price sheets); the
break-even table varies the cached price from 0.1 to 1.0."""
import json, glob
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
from v2 import registry, metrics as M
TOK = AutoTokenizer.from_pretrained(snapshot_download("Qwen/Qwen3-30B-A3B-Instruct-2507", cache_dir="/mnt/cache/taghavi/transformers", local_files_only=True))
n_tok = lambda s: len(TOK(s, add_special_tokens=False)["input_ids"])
OUT_W = 4.0

def cost(u, c, o, cached_price):
    return (u - c) + cached_price * c + OUT_W * o

def v1_ledger(ds, docs, overhead, sum_prompt):
    root = registry.real_index_json(ds).parent; r = {"calls": 0, "input": 0, "cached": 0, "output": 0, "summary_calls": 0}
    for d in docs:
        steps = [json.loads(l) for l in open(root / d / "steps_index.jsonl")]
        r["calls"] += len(steps)
        for s in steps:
            r["input"] += overhead + n_tok(s.get("raw_chunk_text", "")); r["output"] += n_tok(s.get("raw_model_text", "") or "")
        for f in glob.glob(str(root / d / "L_*.jsonl")):
            if f.endswith("L_0.jsonl"): continue
            for l in open(f):
                x = json.loads(l); r["calls"] += 1; r["summary_calls"] += 1; r["input"] += sum_prompt; r["output"] += n_tok(str(x.get("chunk", "")))
    return {k: int(v) for k, v in r.items()}

def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="test"); a = ap.parse_args()
    out = {}
    for ds in ("musique_32k", "qasper_64k"):
        texts_all = json.loads((registry.CACHE / "s6" / ds / f"documents_{a.part}.json").read_text())
        docs = sorted(texts_all)
        led = registry.CACHE / "s6" / f"usage_{ds}_{a.part}.jsonl"
        if not led.exists():
            print(ds, "no S6 ledger yet"); continue
        U = [json.loads(l) for l in open(led)]
        s6 = {"calls": len(U), "input": sum(u["prompt_tokens"] for u in U), "cached": sum(u["cached_tokens"] or 0 for u in U), "output": sum(u["output_tokens"] for u in U)}
        texts = texts_all
        win_tokens = sum(n_tok(t) for t in texts.values())
        from collections import Counter
        kinds = Counter(u["kind"] for u in U); chunk_kind = kinds.most_common(1)[0][0]
        Cc = [u for u in U if u["kind"] == chunk_kind]; Sc = [u for u in U if u["kind"] != chunk_kind]
        overhead = max(0.0, (sum(u["prompt_tokens"] for u in Cc) - win_tokens) / max(1, len(Cc)))  # prompt tokens beyond the window text
        sum_prompt = float(np.mean([u["prompt_tokens"] for u in Sc])) if Sc else 0.0
        s6.update({"chunk_calls": len(Cc), "summary_calls": len(Sc), "kinds": dict(kinds)})
        v1 = v1_ledger(ds, docs, overhead, sum_prompt)
        cr = {"calls": 0, "input": 0, "cached": 0, "output": 0}
        for l in open(f"outputs/rebuttal/C1_contextual_retrieval/{ds}/contexts.jsonl"):
            x = json.loads(l)
            if x["doc_id"] in docs:
                cr["calls"] += 1; cr["input"] += x["prompt_tokens"]; cr["cached"] += x["cached_tokens"] or 0; cr["output"] += x["generated_tokens"]
        r = {"docs": len(docs), "s6": s6, "v1_modelled_input": v1, "cr": cr, "s6_prompt_overhead_per_call": round(overhead, 1)}
        r["relative_cost"] = {f"cached_{p}": {k: round(cost(v["input"], v["cached"], v["output"], p) / cost(cr["input"], cr["cached"], cr["output"], p), 3) for k, v in (("s6", s6), ("v1", v1))} for p in (0.1, 0.25, 0.5, 1.0)}
        r["note"] = "relative cost = system / CR; cached input priced at the given fraction, output at 4; v1 input modelled from S6's overhead"
        # break-even curve (per document of T tokens), from the measured per-call averages of this dataset:
        #   S6 per document token: (calls/doc_token) x [uncached input + p x cached input + 4 x output] per call  -> constant in T
        #   CR per document token: (1/chunk_tokens) x [p x T + (prompt - prefix) + 4 x output] per call           -> grows with T
        n_tok_docs = win_tokens
        s6_per_tok = {p: cost(s6["input"], s6["cached"], s6["output"], p) / n_tok_docs for p in (0.1, 0.25, 0.5, 1.0)}
        rows = [json.loads(l) for l in open(f"outputs/rebuttal/C1_contextual_retrieval/{ds}/contexts.jsonl") if json.loads(l)["doc_id"] in docs]
        c_tok = float(np.mean([x["prompt_tokens"] - x["prefix_tokens"] for x in rows])); c_out = float(np.mean([x["generated_tokens"] for x in rows]))
        chunk_tok = n_tok_docs / max(1, len(rows))
        def cr_per_tok(T, p): return (p * T + c_tok + OUT_W * c_out) / chunk_tok
        r["break_even"] = {"cr_chunk_tokens": round(chunk_tok, 1), "cr_call_extra_tokens": round(c_tok, 1), "cr_output_per_call": round(c_out, 1),
                           "s6_cost_per_doc_token": {str(p): round(v, 3) for p, v in s6_per_tok.items()},
                           "doc_tokens_where_s6_equals_cr": {str(p): round((s6_per_tok[p] * chunk_tok - c_tok - OUT_W * c_out) / p) for p in s6_per_tok},
                           "relative_cost_s6_over_cr_by_doc_tokens": {str(T): {str(p): round(s6_per_tok[p] / cr_per_tok(T, p), 3) for p in s6_per_tok} for T in (8000, 16000, 32000, 64000, 128000, 256000)}}
        out[ds] = r
        print(ds, json.dumps(r)[:900], flush=True)
    (registry.RESULTS / "S6" / f"cost_{a.part}.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
