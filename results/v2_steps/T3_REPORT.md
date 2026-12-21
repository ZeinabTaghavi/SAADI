# Target 3 report: why S1 + RM3 beats the memory hop on QASPER-64K, and a hop that works with RM3

1. **Question.** On test, S1 + RM3 scores 29.6 on QASPER-64K, against 28.2 for S1 + hop (S2), 27.6 for S2b and 27.9 for S1. Why does plain text feedback beat the memory hop there, and is there a hop that beats RM3 or adds to it?

2. **Cause (dev diagnostics, `results/v2_steps/T3/loop.md`).**
   - QASPER questions rarely name an entity ("did they crowdsource annotations?").
   - The hop still finds a pivot in 262 of 401 dev questions, but on generic paper records ("ml model", "eval split", "fig figref21"). Only 30% of the names it adds occur in the gold text, against 55-62% of RM3's words.
   - RM3 itself moves only +6/-4 dev queries (+0.5 [-0.5, +2.0]). The test gap of +1.7 is about 9 questions in 16 papers.
   - The gated hop S2b already removes the hop's damage on QASPER: +0.2 on dev, -0.3 on test, both against S1.
   - In short, QASPER is a vocabulary-mismatch task. The memory has nothing entity-shaped to hop through, while RM3 brings in the paper's own words.

3. **Loop.** An idea agent and a fresh judge agent each round, both Claude sub-agents; the judge saw only the state, constraints and ideas. Three rounds, about 30 minutes. Dev variants tried for target 3: 13 (MRF 7 expansions incl. controls, G-hop 2, stacks 3, plus the S2b control). Test printed once, for one setting.

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Memory relevance feedback (records of the top 10 as feedback) | 7 | 5.5 | dropped | **Dropped by its pre-check** (fixed by the round-2 judge before the run: at least 30% of its words in the gold text) | Dev: 16% of its words in gold (RM3 62%); HR@10 25.7 vs S1 26.9 (**-1.2 [-2.7, -0.2]**); frozen = live; shuffled-record control 27.7 |
| Specificity-gated hop (G-hop, pivot named in at most k documents) | 5 | 6.5 | 6 | Dropped on dev (rule: MuSiQue >= S2b - 0.3) | Dev MuSiQue: fires on 48 of 279 questions instead of 213; **-1.8 [-3.6, -0.4]** vs S2b. QASPER: fires on 4 |
| Hop names filtered by agreement with the top 20 | 4 | dropped | - | Dropped (feedback with extra steps) | - |
| Per-query router (hop or RM3) | 4 | dropped | - | Dropped; replaced by one fixed stack | - |
| Fixed stack S1 + RM3 + S2b in one query | - | 5 | 6 | **Not adopted on dev**: QASPER dev -1.0 [-2.7, +0.3] vs S1 + RM3, lower bound under the -1.0 margin | **Test (printed once, primary_T3.json sha256 1cd44f21):** MuSiQue-32K **83.4** (+0.8 [-0.3, +2.0] vs S1 + RM3; **+1.4 [+0.0, +2.9]** vs S1), QASPER-64K 29.1 (-0.5 [-1.7, +0.4]; **+1.5 [+0.5, +2.4]** vs S2b), NovelHopQA 21.4 (+0.2), LooGLE 96.9 (+0.1) |

4. **Expected movement (written in round 3, before the runs).** G-hop: QASPER about equal to S1, MuSiQue 82.4-82.6. Stack: QASPER 29.6 ± 0.4, MuSiQue 82.4-82.8. Memory feedback: non-inferior to RM3. Observed: G-hop lost the MuSiQue gain. The stack was higher than expected on MuSiQue test (83.4) and inside the expected QASPER band (29.1). Memory feedback was clearly worse than RM3.

5. **Reading.** RM3 beats the hop on QASPER because the questions name no entity the memory can pivot on. The memory's own vocabulary (generic method words in record descriptions) is worse feedback than the paper's text: shuffling record contents removes the harm, so it is the content, not the extra words. The hop and RM3 do not conflict on MuSiQue: stacked, they give the best MuSiQue-32K number of the study (83.4, against 78.4 for v1). On QASPER the stack costs 0.5 against RM3 on test and 1.0 on dev; that is inside the noise of 12-16 papers, but over the margin fixed for dev. The honest sentence: on scientific papers, document-level feedback, not entity hops, gives the gains; the memory helps through its links (MuSiQue, probe), not through its vocabulary.

6. **Controls in the same code.** S1, S1 + RM3 (same base, depth 10, 8 terms, lambda 0.25), S2b, frozen records (memory feedback), shuffled record contents, idf-matched random tokens. Contextual Retrieval: see the table rows C_cr. Live minus frozen does not apply to the stack (query time only; its hop part is S2b: M +0.3 / Q +0.6 / N +0.0).

7. **Learned (input to the next loop).** The real-data gains of the memory come from entity links on entity-centred questions (MuSiQue); on topic questions (QASPER) the memory has no handle, and adding its words hurts. Stateful gains need data where an entity's later-learned name or role is what the question uses: that is target 2's DetectiveQA test, not QASPER.

8. **Files and command.** `experiments/v2_steps/T3/scripts/` (`diag_rm3_vs_hop.py`, `t3_feedback.py`, `t3_ghop.py`); results in `results/v2_steps/T3/`. Dev: `python experiments/v2_steps/T3/scripts/t3_ghop.py --part dev`; test (once): `--part test --only s2b,stack_s2b`. CPU only, about 10 minutes.
