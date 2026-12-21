"""Provisional labels for the S5 gate (Zeinab's manual labels replace them when present): Qwen3.5-27B, not the
indexing model, non-thinking, temperature 0, seed 42, one pair per call with the same evidence passage. Labels every
real pair that either check version answered YES, and every real pair with a relation word in its context.
Writes results/v2_steps/S5/labels_provisional.jsonl (S / D / ?), every row marked provisional."""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s5_evidence import evidence
from s5_check import BOOKS, ctx
from v2 import registry

OUT = registry.RESULTS / "S5"
PROMPT = """You are annotating characters in the novel "{book}".

Passage from the novel:
"{passage}"

Name 1: "{x}" ({xs})
Name 2: "{y}" ({ys})

Do Name 1 and Name 2 refer to one and the same individual in this novel? Use the passage and your knowledge of the novel.
Reply with exactly one letter: S (same individual), D (different individuals, even if closely related) or ? (cannot tell)."""

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-path", required=True); ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--pairs", default="pending_pairs.jsonl"); ap.add_argument("--all", action="store_true", help="label every pair (merge test)"); a = ap.parse_args()
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in (OUT / a.pairs).open()}
    yes = set()
    for f in ("check_answers.jsonl", "check_answers_v2.jsonl"):
        if (OUT / f).exists():
            yes |= {json.loads(l)["pair_id"] for l in (OUT / f).open() if json.loads(l)["answer"] == "YES"}
    todo = list(pairs.values()) if a.all else [p for pid, p in sorted(pairs.items()) if p["set"] == "real" and (pid in yes or p.get("hard_negative_hint"))]
    from s5_evidence import evidence_v3
    ev = evidence_v3 if a.all else evidence  # merge test: the same causal passage as check v3
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model_path)
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(book=BOOKS.get(p["book"], p["book"]), passage=ctx(ev(p), 700), x=p["x"], xs=ctx(p["x_sentence"], 200),
                                                                                    y=p["y"], ys=ctx(p["y_sentence"], 200))}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in todo]
    llm = LLM(model=a.model_path, tensor_parallel_size=a.tp, max_model_len=8192, seed=42, gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=8, seed=42))
    with (OUT / ("labels_provisional.jsonl" if not a.all else "labels_provisional_" + a.pairs.split("_")[0] + ".jsonl")).open("w") as fh:
        for p, o in zip(todo, outs):
            t = o.outputs[0].text.strip().upper()
            lab = "S" if t.startswith("S") else ("D" if t.startswith("D") else "?")
            fh.write(json.dumps({"pair_id": p["pair_id"], "label": lab, "model": "Qwen/Qwen3.5-27B", "provisional": True}) + "\n")
    print(f"[S5] provisional labels: {len(todo)} pairs", flush=True)

if __name__ == "__main__":
    main()
