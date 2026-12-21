# S5 (target 4) improvement loop

Agents: Claude idea agent and a fresh Claude judge agent per round (Agent tool); the judge sees only the state, constraints and ideas.

## State (21 Dec, 18:35)
- Gate (plan): <= 4 wrong in the first 40 real YES, <= 2 YES on 30 hard negatives, probe SAME recall >= 70%. Labels provisional (Qwen3.5-27B).
- Check v1 (several pairs per call): recall 24%, 6 wrong, 1 hard-negative YES. Check v2 (one pair, passage <= 700 chars): recall 26%, 5 wrong, 0 hard-negative YES. Both fail.
- Probe SAME pairs: passage holds both names for 25 of 50 (v2 says YES on 13); the other 25 have no evidence in the passage (NO on 23).

## Round 1 ideas: 1 evidence gate (no call without a co-mention), 2 pointer prompt + log-prob threshold, 3 better passage (BM25 sentences; verbatim quote at extraction), 4 reframe S5 as a precision filter, 5 gate on evidence-bearing pairs
## Round 1 judge (fresh): 4: 8, 1: 7, 3: 6, 5: 5, 2: 4
Changing the gate after two failures is honest only as a declared third attempt; better, plant a fresh probe set and keep the 50 inspected pairs as dev.

## Free replay (`experiments/v2_steps/S5/scripts/s5_replay.py`, `results/v2_steps/S5/replay.json`)
Causal co-mention E holds for 50/50 probe SAME pairs (the evidence exists; v2's passage missed half) and for 52% of real pairs (63% of provisional SAME, 55% of provisional DIFFERENT). v2 with E=0 -> UNSURE: probe recall 26% (same), 7 wrong in the first 40 real YES (worse), 1,966 calls instead of 3,783.

## Round 2 ideas (idea agent): 1 write S5 up as a negative now (+ 100-pair human audit sheet), 2 one diagnostic rerun with a causal passage builder (co-mention sentences first; decision: <= 3 wrong in 40, precision >= 0.85, <= 2 hard-negative YES), 3 fresh probe set only if 2 passes
## Round 2 judge (fresh): 1: 6, 2: 4, 3: 2
"0.90 needed" is not derived; 0.73 is unmeasured against the real alternative (no merge). Most informative: an offline merge ablation (no merge / check-YES / label-SAME oracle / all pending) scored on dev retrieval.
Offline fact: the v3 passage builder (`s5_evidence.evidence_v3`) puts both names in the passage for 42 of 50 probe SAME pairs (v2: 25).
