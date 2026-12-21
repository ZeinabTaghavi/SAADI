# S5 report: identity at index time (target 4)

1. **What changed.** S5 tested a short LLM check that decides whether two records name the same character (pending links instead of the model's NEW / SAME AS, plan part 3). Both offline gates of the plan failed, so the probe rebuild was not spent. Instead, an offline merge test on the 7 NovelHopQA dev books measured what identity merges do to retrieval at all.

2. **Expected movement (written before the runs).**
   - **Plan:** links on the probe from 24 to 32-40 of 90; at most 2 wrong in 30 audited real merges.
   - **Merge test** (`S5/loop.md`, before any number): the effect is below what 7 books can detect. Report identity value = A2 - A4, check value = A1 - A0, harm = A3 - A0. Close S5 with these numbers; do not spend the rebuild.

3. **Setup.**
   - Check model: Qwen3-30B-A3B-Instruct-2507 (the indexing model), greedy.
   - Provisional labels: Qwen3.5-27B, a different model; every number that uses them is **provisional**.
   - Scoring: S1 (`primary.json`, sha e9a96af7). Dev split only; no test number was printed for S5.
   - Loop: Claude idea agent plus a fresh Claude judge agent each round (Agent tool), 3 rounds. Dev variants tried for target 4: **8** (check v1, v2, v2 with an evidence gate, v3 passage; merge arms A1-A4).
   - Commit of this report: see the git log ("S5 report").

4. **Result.**

   **Offline gate of the plan** (probe pairs plus 1,325 real pairs with provisional labels):

   | Check | Probe recall (need >= 70%) | Wrong in first 40 real YES (need <= 4) | Hard negatives YES (need <= 2) | Gate |
   |---|---|---|---|---|
   | v1 (up to 3 pairs per call) | 24% | 6 | 1 | fail |
   | v2 (one pair, passage <= 700 chars) | 26% | 5 | 0 | fail |
   | v2 + evidence gate (no call without a causal co-mention) | 26% | 7 | - | fail |
   | v3 passage (co-mention sentences first; offline only) | passage holds both names for 42 of 50 probe pairs (v2: 25) | precision 0.65 against labels on 5,248 dev pairs | - | not a gate run |

   **Merge test**, 7 NovelHopQA dev books, S1 scoring:
   - 5,248 candidate pairs from a fixed token rule; 449 of 451 questions are touched.
   - Columns: HR@10 on all 451 questions; difference with its document-bootstrap interval; per-question sign-flip p; questions gained / lost.

   | Arm | Pairs merged | Records | HR@10 | vs | Difference | p | + / - |
   |---|---|---|---|---|---|---|---|
   | A0 no merge | 0 | 4,019 | 22.2 | | | | |
   | A1 check v3 says YES | 328 | 3,740 | 22.2 | A0 | +0.0 [-0.6, +0.6] | 1.0 | 2 / 2 |
   | A2 label SAME (provisional) | 255 | 3,794 | 21.5 | A0 | -0.7 [-1.5, +0.4] | 0.38 | 1 / 4 |
   | A3 all candidates | 5,248 | 2,947 | 21.5 | A0 | -0.7 [-1.9, +0.3] | 0.37 | 1 / 4 |
   | A4 placebo (DIFFERENT, matched on link counts) | 255 | 3,791 | 22.0 | A0 | -0.2 [-0.8, +0.6] | 1.0 | 1 / 2 |
   | **Identity value** A2 - A4 | | | | | **-0.4 [-1.5, +0.4]** | 0.62 | 1 / 3 |

5. **Reading.**
   - **The check:** it cannot reach the plan's gate. On the probe it misses most true pairs, because the evidence often isn't in the passage it sees (fixed in v3: 42 of 50). On real books its precision is about 0.65-0.73.
   - **The merges:** even "correct" merges do not help retrieval on real books. Merging the provisional SAME pairs moves 5 of 451 questions, 4 of them down, and is no better than merging matched DIFFERENT pairs.
   - **Why the 4 losses happen:** each one is about a main character: Betsy and Dolly in Anna Karenina, Marius in Les Misérables, Dorothea in Middlemarch. Merging pulled a hub record ("Anna's friend", "Mrs. Casaubon", "Dodo") into a name the question already uses. That record already links to hundreds of chunks, so the merge spreads its words over more chunks and dilutes the score.
   - **Why the probe is different:** there, identity helped because the second name was rare and late. NovelHopQA questions name characters as the text names them, so there is nothing for identity to bridge.
   - **Consistency with S2b:** this is the same reason the gated hop works only through records linked to at most 5 chunks.

6. **Decision.** S5 is **dropped**: both plan gates failed, and identity value = -0.4 on dev. The S5 probe rebuild was **not spent** (rebuild budget unchanged). The human audit sheet (`results/v2_steps/S5/audit_100.md`, 50 provisional YES and 50 NO, blind) is ready for Zeinab. If her labels change the precision a lot, the gate rows above are re-read; the merge test does not depend on them except arms A2 and A4.

7. **Cost.**
   - Check calls (Qwen3-30B, 4 GPUs):
     - v1: 1,971 calls (0.52M input / 14k output tokens, 128 s).
     - v2: 3,783 calls (1.00M / 7.6k, 181 s).
     - v3 on dev: 5,248 calls (1.32M / 10.5k, 198 s).
   - As an index-time step on the 7 dev books, v3 would add 5,248 short calls: about 0.7 per candidate record, and far below one call per chunk.
   - Provisional labels (Qwen3.5-27B): 6,573 pairs.
   - GPU time: about 1.5 hours in total, including model loading.

8. **Files and command.**
   - Scripts: `experiments/v2_steps/S5/scripts/`:
     - `s5_check.py --version v1|v2|v3 [--pairs dev_pairs.jsonl]`
     - `s5_gate.py`
     - `s5_replay.py`
     - `s5_dev_pairs.py`
     - `s5_label_provisional.py`
     - `s5_merge.py`
   - Results: `results/v2_steps/S5/`: `gate.json`, `gate_v2.json`, `replay.json`, `dev_pairs.jsonl`, `check_answers_v3_dev.jsonl`, `labels_provisional_dev.jsonl`, `merge_test.json`, `loop.md`.
   - Reproduce the merge test: `bash experiments/v2_steps/S5/run_dev_merge.sh` (GPUs 0-3, seed 42; about 40 minutes).

**Loop table**

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Reframe S5 as a precision filter | 8 | merged | - | merged into the merge test | - |
| Evidence gate (no call without a co-mention) | 7 | - | - | built (replay, free) | recall 26%, 7 wrong in 40: no better |
| Better passage (causal co-mention sentences) | 6 | 4 (as a rerun) | - | built offline (v3) | evidence in the passage 42/50 (v2: 25); dev precision 0.65 |
| Change the gate after two failures | 5 | - | - | dropped (honesty) | - |
| Pointer prompt + log-prob threshold | 4 | - | - | dropped | - |
| Write S5 up as negative + human audit sheet | - | 6 | - | built | `audit_100.md` |
| Fresh probe set | - | 2 | - | dropped | - |
| Offline merge test with placebo arm | - | (judge's proposal) | 6 | **built** (best score below 7, so one idea only) | identity value -0.4 [-1.5, +0.4] |

**Learned.** On real novels, identity merges touch main characters whose records are already hubs. A merge adds matches where the question's name already matches, so it dilutes the score rather than bridging. The memory's identity work can only pay off for rare, late-revealed names; the evaluation sets must contain such questions before any S5-like change can show anything.
