# S4 decision report (after S1 to S3)

**Result: YELLOW.** Green fails, yellow passes on every check. By the plan: continue (S5, S6), and the alias-swap result becomes the real-text evidence. That evidence is weak (below). **Waiting for Zeinab's answer before S5.**

Primary setting (plan): BM25, S1 scoring with dev weights, S2 on (`s2_s1_hop_live`; frozen twin at the same λ). The gated hop S2b, kept by its own dev rule, is reported beside it. Numbers: `results/v2_steps/S4/decision_numbers.json` and `results/v2_steps/S4/s2b/decision_numbers.json` (code: `experiments/v2_steps/S4/scripts/s4.py`), all from runs computed once.

## Green test (real data, test split, November bridge-query list): fails

Live minus frozen HR@10 on the bridge-query list; needs ≥ +1.0 with the document-level interval above zero after Holm on at least one dataset, and no dataset below -0.3 on all queries.

| Dataset | bridge queries (test) | S2 (primary): bridge | Holm p | all queries | S2b: bridge | S2b: all queries |
|---|---|---|---|---|---|---|
| MuSiQue-32K | 256 | **-2.3 [-4.5, -0.4]** | 0.08 | -0.3 | -1.2 [-3.1, +0.8] | +0.3 |
| QASPER-64K | 329 | +0.6 [-0.9, +2.1] | 1.00 | +1.0 | +1.2 [-0.3, +3.0] | +0.6 |
| NovelHopQA | 263 | +0.0 [-1.0, +1.1] | 1.00 | -1.1 | +0.4 [+0.0, +1.2] | +0.0 |

No dataset reaches +1.0 with an interval above zero. With the primary setting, the all-query no-harm line (-0.3) is also crossed (MuSiQue-32K -0.3, NovelHopQA -1.1). For reference, the same bridge list under S1 alone gives +0.8, +1.2 and +0.0, and under v1 +0.0, +0.6 and +0.4.

## Yellow test (bridge probe, p1b state, cells 1-3, 90 personas): passes

| Check | Needed | S2 (primary) | S2b |
|---|---|---|---|
| live HR@10 | ≥ 15% | **42.2%** | 38.9% |
| live minus frozen | ≥ +10 | **+38.9** (McNemar p < 1e-9) | +35.6 |
| primary minus BM25 + RM3 | ≥ +8, p < 0.05 | **+38.9** (35 / 0 discordant, p = 6e-11) | +35.6 |
| cell 5 (no reveal) hits | ≤ 1 of 30 | **0** | 0 |

## Alias-swap (S3), the real-text evidence for yellow

286 swapped questions on the 9 probe books with gold. The swap costs BM25 only 1.4 points on the saved state (base rate about 20%). Live minus frozen on the swapped question: where the link is stated after the gold chunk, S1 + hop +3.8 [+1.0, +9.1] (McNemar p = 0.06, 132 items); where it is stated before, -5.3 (p = 0.03, 114 items); over all items -0.3. The direction in the "after" group is the one the stateful memory predicts, but it is not significant and the "before" group shows noise of the same size. On the probe build the field scoring (S1, S2, S2b) halves the swap's cost compared with BM25 (drop difference -3.5 [-6.0, -1.0]), but the frozen records protect as much as the live ones.

## What this means

- The memory reaches retrieval only through field scoring (S1): probe 3.3% (v1) → 24.4% (S1) → 42.2% (S2). That gain is all stateful on the probe (frozen 3.3%).
- On real data, the stateful part stays at about zero under every setting tried (v1, S1, five S1b variants, S2, S2b). The non-stateful gain of S1 is real (MuSiQue-32K +3.5 over v1, S2b +4.2) but S1 + RM3 matches it.
- The ungated hop makes live worse than frozen on MuSiQue-32K's bridge list (-2.3): the final records feed more distractor names into the hop. The gate (S2b) removes most of that (-1.2).

## Recommendation (mine; the plan's rule says continue on yellow)

Continue with S5 as the plan says, measured on the probe and on alias-swap, because S5 changes when links form (the "after" group is where a gain should show). Run S6 after S5 on GPUs 0-3. Two needs from Zeinab before S5 can be judged: the 50-row alias hand check (`results/v2_steps/S3/alias_check_50.md`) and the 70 real-character pairs for S5's gate set (I will prepare the candidate sheet for labelling).

**Questions for Zeinab:** (1) Continue on yellow (S5, then S6)? (2) Primary setting for S5 and S6: S2 (plan) or S2b (kept by its own dev rule, no real-data cost)?

**Update, 21 Dec (new working mode).** I am no longer waiting for an answer after S4. Decision, logged in PROGRESS.md: continue on yellow, with S2b as the default hop. It keeps the probe gain (38.9% vs 3.3% frozen) and does not cost real data, whereas S2 costs MuSiQue 2.3 points live vs frozen on the bridge list. S3 part 3 adds this: on LLM-written questions where the name matters, field scoring protects against the swap (drop 17-18 vs BM25 24.7), but frozen records protect equally, so the alias-swap evidence supports the memory's fields, not the stateful part. Targets 2 and 3 (`results/v2_steps/T2/loop.md`, `results/v2_steps/T3/loop.md`) take this up.
