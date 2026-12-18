# S2 report: one hop through the memory at query time

1. **What changed.** At query time, up to 3 pivot records are found by dictionary match of record names and aliases in the query (longest first, titles stripped; a description match never makes a pivot), and up to 8 names are added to the query, rarest first: the pivot's other forms, names of records inside the pivot's descriptions, and names of records whose descriptions contain the pivot's name. The added names carry a weight λ chosen on dev. No LLM call, no rebuild.

2. **Expected movement (written before the run).** Plan: 15 to 25 of the 39 probe personas whose join went the wrong way (form 1 inside the new form-2 record) reach the top 10; MuSiQue-32K +1 to +3; RM3 may recover part of it. Mine: on the p1b probe, cells 1-3 rise from S1's 24.4% to about 40% (form 1 is added for 50 of 90 personas before any scoring, and the gold chunk then matches by its own text); the frozen hop stays near S1 frozen (3%), because the added names rest on late fields; cell 5 stays at 0 (no pivot is found there). On v1 the hop helps less on real data, because the added names enter at weight 1 and dilute long questions. Real data: MuSiQue-32K +1 to +2 over S1, QASPER-64K and NovelHopQA within ±1 (questions there rarely hinge on a second name); RM3 on text gains on MuSiQue-32K too; the hop beats RM3 there by less than 2 points, with an interval that may cross zero.

   **Decisions taken before the run.** Both bases (v1 fusion and S1) because both are cheap. On v1 the names enter at weight 1 (v1's scorer takes a query string). The frozen hop gives each chunk only the names whose supporting fields existed at its step. RM3 uses 8 terms (the hop's budget), feedback depth {5, 10}, λ {0.25, 0.5, 1}, on text (plan control) and on S1 (same-base control). Keep rule, decided on dev: S1 + hop beats BM25 + RM3 on MuSiQue-32K dev with the interval above zero.

3. **Setup.** Saved v1 states and the probe builds, no rebuild. S1 scoring from `primary.json` (S1 method, weights name 1, desc 0.25, summary 0.6). Dev selection hashed in `results/v2_steps/S2/primary_S2.json` (sha256 `730e9676…a81b1`, pushed in commit 8f1d01b before the test numbers): λ 0.25 on S1 (live and frozen), RM3 on text 10 feedback chunks λ 0.5, RM3 on S1 10 chunks λ 0.25.

4. **Result.** Test split, HR@10 (difference from S1 [95% interval]). Full tables: `results/v2_steps/S2/numbers.md`.

| Row | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE | Probe 1-3 (p1b) |
|---|---|---|---|---|---|
| v1 fusion | 78.4 | 27.4 | 21.2 | 97.3 | 5.6 |
| v1 + hop | 77.5 (hop effect -1.0) | 22.0 (**-5.4**) | 17.1 (**-4.2**) | 93.4 | 53.3 |
| S1 | 82.0 | 27.9 | 21.2 | 96.8 | 24.4 |
| **S1 + hop (S2)** | 82.0 (+0.0 [-1.6, +1.6]) | 28.2 (+0.3 [-0.6, +1.3]) | 20.6 (-0.7 [-2.0, +0.6]) | 96.4 (-0.4) | **42.2** (+17.8, p < 0.001) |
| S1 + hop, frozen records | 82.3 | 27.3 | 21.7 | 96.7 | 3.3 |
| BM25 + RM3 (text) | 75.0 | 24.6 | 20.6 | 96.2 | |
| S1 + RM3 | 82.6 (+0.6) | 29.6 (**+1.7**) | 21.2 (+0.0) | 96.8 | 24.4 |

S1 + hop minus BM25 + RM3 on test: MuSiQue-32K **+6.9** [+3.4, +10.7], QASPER-64K **+3.6**, NovelHopQA +0.0. S1 + hop minus S1 + RM3: -0.6, **-1.4**, -0.7. Live minus frozen under S1 + hop: M -0.3, Q +1.0 [-0.1, +2.0], N -1.1 [-2.2, +0.0]. Probe (p1b state): cells 1-3 42.2% live against 3.3% with the frozen hop; cells 6-8 54.4% against 3.3%; cell 4 (reveal before the gold) 40.0% for live and frozen alike; cell 5 0 of 30. Of the 39 personas whose join went the wrong way (form 1 inside the new form-2 record), 26 reach the top 10 with S1 + hop, against 2 with S1 alone. Added names per query: 5.5 (MuSiQue-32K), 5.6 (QASPER-64K), 7.5 (NovelHopQA), 3.4 (LooGLE), 1.1 (probe p1b).

5. **Reading.** The hop does exactly what it was built for: where the ledger holds a link that no record field reached at the gold chunk, the added name lets the gold chunk match by its own text. The probe numbers follow the design, including both controls: the frozen hop stays at 3% when the reveal comes after the gold chunk and rises to 40% when it comes before (cell 4), and nothing happens without a reveal (cell 5). On real data the hop is neutral on S1 and harmful on v1: real questions name main characters whose records link to many other names, so most of the 5 to 8 added names are noise, and only a small λ (0.25) survives the dev search. Generic expansion on the same base (S1 + RM3) is slightly better on real data (QASPER-64K +1.7 over S1). The plan's control (RM3 on text) is weak, because RM3 on 100-token chunks without the S1 fields loses to S1 itself; the fairer control is S1 + RM3, which the hop does not beat on real data. The stateful part on real data is still zero (live minus frozen within ±1.1).

6. **Decision.** **Keep** by the plan's rule (on MuSiQue-32K dev, S1 + hop beats BM25 + RM3 by +8.6 [+5.7, +11.5]). Reported with its cost: on real data the hop does not beat its own base and loses to S1 + RM3. The hop on v1 is reported as the other cell of the 2x2, not kept. The primary setting for S4 is S1 + hop (plan, S4).

7. **Cost.** No LLM call, no GPU, no rebuild. Dev grid about 90 s, test application about 90 s on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S2/run_all.sh`. Code: `experiments/v2_steps/common/v2/hop.py` (pivots, added names, availability steps), `experiments/v2_steps/S2/scripts/s2.py`, `s2_report.py`; engine switch `term_mask` in `scorer.py`. Results: `results/v2_steps/S2/` (primary_S2.json, numbers). Cache: `/mnt/cache/taghavi/saadi_v2/runs/S2/` (rankings and the added names of every query).
