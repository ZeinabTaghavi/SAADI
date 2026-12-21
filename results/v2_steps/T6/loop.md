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
