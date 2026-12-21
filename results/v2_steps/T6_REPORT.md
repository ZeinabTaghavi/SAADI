# Target 6 report: the tie with Contextual Retrieval

1. **Question.** Is any v2 setting clearly ahead of Contextual Retrieval (CR) on real data? If not, say it plainly.

2. **Plain answer: no.** No v2 setting is clearly ahead of CR on real data.
   - **The earlier QASPER-64K gap was RM3's.** S1 + RM3 was +2.1 [+0.1, +4.1] over CR on QASPER-64K test, but RM3 lifts CR by the same amount (+2.1 [+0.7, +3.5] on test, +3.7 on dev).
   - **Against CR + RM3, the memory ties on every dataset** (test, printed once):

     | Dataset | S1 + RM3 minus CR + RM3 |
     |---|---|
     | MuSiQue-32K | +0.3 [-2.4, +2.8] |
     | QASPER-64K | +0.0 [-2.1, +2.1] |
     | NovelHopQA | -1.3 [-3.7, +1.2] |
     | LooGLE | +0.2 [-0.3, +0.7] |

   - **What can be claimed:** non-inferiority within margins fixed on dev. It holds for S1 + RM3, but only as an exploratory result, because its test numbers were seen before the margins were set (section 5). The memory's measured advantage stays on the synthetic probe with later-revealed names (42% against 3% for frozen records).

3. **Loop.** Each round used a Claude idea agent and a fresh Claude judge agent; the judge saw only the state, the constraints and the ideas. Three rounds, about 40 minutes. Dev variants tried for target 6: 7 (CR + RM3, BM25 + RM3, two RRF fusions, three hit unions), plus one subset diagnostic. Test was printed once, for the CR + RM3 control. The non-inferiority margins were hashed before any S6 test number.

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Fusion of memory and CR (RRF of CR+RM3 and S1+RM3) | 3 | dropped | - | Dropped: an ensemble of two indexes; the union of hits is kept as a diagnostic | Dev: RRF 82.4 / 27.7 / 22.2 against CR+RM3 83.2 / 29.4 / 21.1 (MuSiQue / QASPER / NovelHopQA). Hit unions on test beat the BM25+RM3 union control by **+3.9 [+2.4, +5.3]** (MuSiQue) and **+2.9 [+1.6, +4.4]** (QASPER): the memory and CR miss different questions |
| Index cost at matched calls (S6 against a CR-500 control) | 7 | merged into S6-ctx | 5 | Not built now (score below 7). The S6 build is queued; S6-ctx with a window-only ablation is the candidate if S6 holds | - |
| Books longer than CR's window | 6 | 7 (DetectiveQA) | 2 (NovelHopQA) | Dropped: the regime does not occur or cannot be tested | DetectiveQA novels are 61K-183K tokens, under the model's 262K window. NovelHopQA: 7 of 16 books exceed it, but on the 137 dev questions whose evidence spans CR segments every method scores 0% under the strict rule. Test has 45 such questions in 2 books, under the 80-question, 4-book bar fixed in round 3 |
| Lexical-gap subset | 4 | dropped | - | Dropped (reads as fishing under a full-set tie) | - |
| Non-inferiority against CR + RM3, pre-registered | 5 | 6 | **7** | **Built**: margins fixed on dev and hashed (`primary_T6_noninf.json`, sha256 1f3df262) | Exploratory (S1 + RM3, test already seen): non-inferior on MuSiQue-32K (diff +0.3, one-sided lower bound -1.9 > -3.71, Holm p 0.004) and QASPER-64K (+0.0, -1.7 > -1.86, Holm p 0.04). The confirmatory test is reserved for S6 + RM3 |

4. **Expected movement (written before the runs).**
   - Idea agent: RRF +1 to +2.5 over CR + RM3; union headroom +4 to +6.
   - Judge: S1 + RM3 likely non-inferior on MuSiQue-32K, borderline on QASPER-64K.
   - Observed: RRF gave no gain; the headroom was +3.9 / +6.2 on dev and +6.0 / +6.0 on test; non-inferiority went as the judge expected.

5. **Non-inferiority (pre-registered, `results/v2_steps/T6/primary_T6_noninf.json`).**
   - **Margins:** δ = half of the lower 95% bound of CR + RM3's gain over BM25 + RM3 on dev. That gives MuSiQue-32K 3.71 (dev gain +10.4, lower bound +7.4) and QASPER-64K 1.86 (gain +6.5, lower bound +3.7).
   - **NovelHopQA is descriptive only.** CR shows no gain over BM25 there (+0.0), so δ would be 0 and the test would mean nothing.
   - **Test rule:** one-sided, documents resampled, Holm over the two datasets.
   - **Primary system:** S6 + RM3, once its test build exists.

6. **Controls in the same code.** CR, CR + RM3, BM25 + RM3, S1 + RM3, union with BM25 + RM3, union with CR. The frozen and summary-only controls are in the table's control rows.

7. **Learned (input to the next loop).** CR and the memory are two forms of document expansion that tie on average but help different questions. Neither a rank fusion nor a feedback step captures that: the question-level complementarity is real but not yet usable without an LLM at query time. The one place the memory is structurally ahead, later-revealed identity, does not occur in these benchmarks (target 2), and the longer-than-window regime is untestable under the strict rule.

8. **Files and command.** `experiments/v2_steps/T6/scripts/`:
   - `t6_fusion.py --part dev|test`: CR + RM3, fusions, unions.
   - `t6_segments.py`: the window subsets.
   - `t6_noninf.py --margins | --evaluate STEP METHOD`.
   - `t6_vs_cr.py`.

   Results are in `results/v2_steps/T6/`. CPU only, about 25 minutes.
