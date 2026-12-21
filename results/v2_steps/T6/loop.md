# Target 6 (the tie with Contextual Retrieval): loop log

## Step A. State (test split, saved runs; no new setting, no new test print; `results/v2_steps/T6/vs_cr_test.json`)
Paired bootstrap over documents, exact McNemar, Holm over the three real datasets per setting. HR@10, setting vs Contextual Retrieval (standard: context + chunk in one field):

| Setting | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE |
|---|---|---|---|---|
| CR (reference) | 81.6 | 27.5 | 22.3 | 96.9 |
| v1 | **-3.2 [-5.3, -1.0]** (Holm 0.01) | -0.1 | -1.1 | +0.4 |
| S1 | +0.3 [-2.2, +2.9] | +0.4 | -1.1 | -0.1 |
| S2b | +1.0 [-1.6, +3.5] | +0.1 | -0.9 | +0.1 |
| S1 + RM3 (control, no memory hop) | +1.0 | **+2.1 [+0.1, +4.1]** (Holm 0.12) | -1.1 | -0.1 |
| T3 stack (not adopted) | +1.8 [-0.8, +4.3] (Holm 0.54) | +1.6 [-0.7, +3.9] | -0.9 | +0.0 |
| CR as a field | +0.5 | +0.1 | +0.2 | -0.1 |

Reading so far: v1 was significantly behind CR on MuSiQue-32K; v2 closes that gap (S1 +0.3, S2b +1.0, stack +1.8), but no v2 setting is significantly ahead of CR on any real dataset after Holm. The one bootstrap interval above zero (S1 + RM3 on QASPER) is RM3's gain, not the memory's. If nothing else changes this, the plain statement is: v2 ties Contextual Retrieval on retrieval quality on the three benchmarks; its case rests on cost (target 5, S6) and on information order (target 2, DetectiveQA).

## Round 1 ideas (idea agent): 1 matched index cost (S6 vs a CR-500 control), 2 memory + CR fusion (RRF), 3 documents longer than CR's window (DetectiveQA, CR-W), 4 lexical-gap subset fixed in advance, 5 TOST equivalence framing
## Round 1 judge (fresh): 1 7, 3 6, 5 5, 4 4, 2 3
CR-500 with one shared context is half a strawman: use batched CR-500 (one call per window writing 5 contexts) and price CR with its cached prefix. RRF is an ensemble trick (two indexes); keep only the union headroom as a diagnostic. A +-2 TOST margin is unreachable with 16 papers / 9 books.

## Dev results (CPU, `results/v2_steps/T6/fusion_dev.json`)
| Dev HR@10 | CR | CR + RM3 | S1 + RM3 | RRF(CR+RM3, S1+RM3) | RRF(CR+RM3, BM25+RM3) | union of hits |
|---|---|---|---|---|---|---|
| MuSiQue-32K | 83.5 | 83.2 | 82.4 (-0.7 vs CR+RM3) | 82.4 | 77.8 | 87.1 (**+3.9**) |
| QASPER-64K | 25.7 | 29.4 (**+3.7** over CR) | 27.4 (-2.0) | 27.7 | 25.7 | 35.7 (**+6.2**) |
| NovelHopQA | 21.1 | 21.1 | 22.0 (+0.9) | 22.2 (**+1.1**) | 21.3 | 23.7 |
| LooGLE | 94.1 | 93.9 | 94.3 | 94.1 | 94.1 | 95.1 |
RM3 lifts CR as much as S1 on QASPER, so the test "+2.1 over CR" of S1 + RM3 is RM3's gain. Against CR + RM3, v2 is behind on dev for MuSiQue and QASPER. The two systems fail on different questions (union +3.9 / +6.2), but RRF does not turn that into a gain.

## Round 2 (idea agent revised; fresh judge): DetectiveQA vs CR at the true window 7, S6-ctx 6, non-inferiority 6
Step 0 (dev): the S1 union beats the BM25 union (+2.5 MuSiQue, +3.2 QASPER) and the CR-pair union (+1.8, +4.7), so the complementarity is not just two rankers disagreeing.
## Facts before round 3: DetectiveQA novels 61K-183K tokens (< 262K window: CR sees every book); NovelHopQA 7 of 16 books exceed CR's window (5 in dev, 2 in test); cross-segment dev questions: 0% for every method under the strict rule.
## Round 3 (fresh judge): non-inferiority 7, S6-ctx 5, cross-segment subset 2. Built: non-inferiority (margins hashed). Report: results/v2_steps/T6_REPORT.md.
