# S7 report: what the reader receives (target 7)

1. **What changed.** Retrieval stays fixed; S7 changes only what the reader gets. On MuSiQue-32K (dev 279, test 621 questions), one reader (Qwen3-30B-A3B-Instruct-2507, greedy, seed 42, 64 tokens, the C5 prompt, SQuAD F1) receives contexts packed from each system's ranking at 3,000 tokens (and 1,000 as a control): ranked chunks as raw text ("plain"), or each chunk with its previous and next chunk ("nb"), or nb plus a one-line memory note per unit ("note", plan). The design came from a 3-round idea/judge loop (`S7/loop.md`, fresh Claude judge each round; best score 7) and was pre-registered in `S7/primary_S7.json` (sha 3585c864) before any reader call.

2. **Expected movement (written before the runs, from `primary_S7.json`).** C1 (S2b nb - CR nb): +1 to +2 F1. C2 (plain): +2 to +4. C3 (vs CR + RM3): 0 to +1.5. C4 (S2b vs S1, hop isolation): about 0. S6 within 1 F1 of CR: uncertain. Gold - top 10 on the all-gold subset: +10 to +15; gold + neighbours vs gold: about 0. Memory note: 0 to +1, likely dropped.

3. **Setup.** Rankings: S2b, S1, CR, CR + RM3 (T6 code), BM25, and S6 (test only, cost-matched cheap build). Same packer and token budget for every arm; an audit asserts that every non-note context is raw chunk text. Statistics: document bootstrap (10,000, seed 42), Holm over C1-C4, McNemar on coverage (all evidence in context). Note rule (plan, dev): keep the note only if note - no note >= +1 F1 with the interval above zero; CR's context as the note is its control. Variants tried on dev for this target: 2 packagings (plain, nb), 2 budgets, 2 notes, plus 2 exploratory note controls added after the dev results (placebo note from random records of the same document; CR note matched to the question).

4. **Result (F1, test printed once; dev in brackets).**

   | Contrast | Test | Dev | Coverage (test, all evidence in context) |
   |---|---|---|---|
   | **C1** S2b nb - CR nb (primary) | +0.85 [-0.71, +2.41], Holm p 0.84 | -0.19 | 51.7 vs 45.9, McNemar 60 vs 24, p < 0.001 |
   | **C2** S2b plain - CR plain | **+2.25 [+0.81, +3.76], Holm p 0.006** | +2.70 | 44.9 vs 33.2, 94 vs 21, p < 0.001 |
   | C3 S2b nb - CR + RM3 nb | +0.47 [-1.31, +2.23], Holm p 0.84 | +1.29 | 51.7 vs 48.6, 54 vs 35, p 0.06 |
   | C4 S2b nb - S1 nb | -0.61 [-1.85, +0.63], Holm p 0.84 | -1.49 | 51.7 vs 50.4 |
   | S6 nb - CR nb (non-inferiority, margin -1) | +2.06 [+0.68, +3.52]; one-sided lower bound +0.89: **non-inferior** | (no dev build) | 47.0 vs 45.9 |
   | Memory note: S2b note - S2b nb | **+2.0 [+0.3, +3.9]** | **+3.2 [+1.8, +4.8]** (kept by the plan rule) | same chunks |
   | CR note - CR nb (control) | +1.4 [-0.5, +3.2] | -2.6 | same chunks |
   | S2b note - CR note | +1.5 [-0.3, +3.6] | +5.7 | |
   | *Exploratory:* placebo note - S2b nb | +0.8 [-0.8, +2.2] | +0.4 | same chunks |
   | *Exploratory:* S2b note - placebo note | +1.2 [-0.7, +3.2] | +2.9 [+0.0, +6.1] | |
   | *Exploratory:* question-matched CR note - CR nb | +1.2 [-0.3, +2.7] | +0.6 | |
   | *Exploratory:* S2b note - question-matched CR note | +1.6 [-0.3, +3.7] | +2.5 [-0.1, +5.0] | |

   - **Reader ceiling (test):** gold chunks alone 39.0 F1; all of S2b's top 10 24.7. On the 98 questions with all gold in S2b's top 10: gold 55.4 vs top 10 43.7 (+11.7 [+6.2, +17.2]). Gold + neighbours vs gold: **-6.2 [-8.5, -3.9]** (expected about 0). Gold padded to 3,000 tokens with S2b's or CR's top non-gold chunks: 26.7 / 25.3, i.e. 12-14 F1 below gold alone, with all evidence present.
   - **Neighbours:** help BM25 (+1.8 [+0.4, +3.3]), not S2b (-0.3) or CR (+1.1, n.s.).
   - **By hops (C1):** 2-hop -0.1, 3-hop +1.2, 4-hop +1.4.
   - **Note audit (test, same code as dev):** 1 question has its answer in a note but in no shown chunk, and the note arm scored 0 on it. The note gain is on questions whose answer is in a shown chunk (+2.4, n 544). Memory notes are 206 tokens per context, CR notes 634.

5. **Reading.**
   - The memory ranking gives the reader better input than CR when chunks are shown as ranked (C2, +2.25 F1, Holm-significant, with all evidence in context for 44.9% of questions against 33.2%). Adding neighbours closes most of the coverage gap, and the F1 gap shrinks to +0.85, not significant. The hop adds nothing over S1 at the reader (C4).
   - The memory note passes the plan's dev rule and holds on test against no note (+2.0, interval above zero). On test it is not shown to beat a placebo note (+1.2) or a question-matched CR note (+1.6); half of its gain could come from the note format itself. The claim "the memory's content helps the reader" is therefore not supported at 95% on test.
   - The main reader loss is distraction, not retrieval: with all evidence present, 3,000 tokens of padding cost 12-14 F1, and even the gold chunks' own neighbours cost 6.
   - S6 (18% of v1's calls) is non-inferior to CR at the reader, and its interval is above zero. Superiority was not pre-registered, and S6 is 4.7 HR@10 below CR at retrieval, so this is reported as non-inferiority only.

6. **Decision.** Packaging: plain remains the default for S2b (nb gives no gain for S2b). The memory note is **kept** by the plan's dev rule, reported with its test result and the two exploratory controls that do not separate it from a placebo. C2 is the one significant reader result for the memory over CR.

7. **Cost.** No index-time calls (all rankings exist). Reader: 13,662 test prompts (22 conditions x 621) in 62 minutes, plus 1,242 exploratory prompts, on GPUs 0-3 (TP 4); dev 5,580 + 558 prompts. No LLM call at query-time retrieval.

8. **Files and command.** `bash experiments/v2_steps/S7/run_all.sh dev`, then `bash experiments/v2_steps/S7/run_rest.sh`, then `s7.py score --part test`, `s7_x.py --part dev_x|test_x`, `s7_audit.py --part dev|test`. Results: `results/v2_steps/S7/` (scores_{dev,test,dev_x,test_x}.json, note_audit_{dev,test}.json, loop.md, primary_S7.json). Contexts and answers: `/mnt/cache/taghavi/saadi_v2/S7/` (MANIFEST.md).

## Second loop: the reader's distraction loss (no reader call spent)

- **Loop:** 3 rounds, one idea agent and a fresh judge each round (Agent tool); full record in `S7/loop2.md`. Best judge score 7 (round 1: sentence pruning with memory names), then 5 and 4 after critique; round 3: 5.
- **Free gate, sentence pruning (dev, `S7/prune_gate_dev.json`):** at 3K, pruning by memory names keeps the answer string in 77.8% of contexts against 86.0% for S2b plain, and does not lower the non-gold share (83.1% against 81.3%). It is no better than question terms (79.6%), and at about 1.7K no better than rank truncation (66.7% against 67.4%). The gate (within 5 points of S2b plain) failed; no reader call.
- **Offline evidence classifier (dev, `S7/cls_gate_dev.json`, `S7/cls_gate_strict_dev.json`):** on a memory-free base, memory features add **+0.043 [+0.032, +0.054] AUC** over string features (capitalised spans), so the memory carries evidence signal that strings do not. But S2b's ranking already uses it: S2b's rank alone (AUC 0.756) matches the classifier (0.754) and keeps more full chains at 1.5K (21.9% against 17.2%). Gate failed; no reader call.
- **Lesson:** the reader's 12-14 F1 distraction loss comes from passages that share the question's names; no name- or link-based filter separates them from the evidence without a judgement about the facts, which the rule against LLM calls at query time excludes. S7 is closed here.
