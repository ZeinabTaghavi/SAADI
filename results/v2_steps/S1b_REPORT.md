# S1b report: query-time variants of S1 (attempt to fix the NovelHopQA dev gap)

1. **What changed.** Five query-time switches on top of S1, each searched on dev with S1's weight grid times its own parameters, each run on live and frozen records by the same code: complementary credit (record fields score only words the chunk text does not match), link strength (record fields of chunks that do not name the record are scaled by γ), query-adaptive memory weight (record fields ×a if the query names a ledger record, ×b if not), entity-first ranking (chunks of the top-R records first, by text), and S1 on a wider grid (S1's best weights sat on the grid edge).

2. **Expected movement (written before the run).** S1 missed the dev keep rule on NovelHopQA by 3 queries (-0.67 against -0.5). Expected: link strength or the query-adaptive weight recover those 3 queries (the lost ones sat at v1 ranks 7-10), complementary credit helps where records dilute the text, entity-first hurts multi-chunk questions. Real-data change from S1 within ±0.5; probe unchanged.

   **Before the variants: what the flipped queries share** (`results/v2_steps/S1b/flips_novelhopqa.md`). 9 dev queries are lost (v1 ranks 7-10, S1 ranks 12-44) and 6 gained (v1 ranks 15-25, S1 ranks 2-10), spread over 6 of 7 books. The lost ones do not differ from the rest in query length (23 against 20 tokens), records linked to the gold chunk (5), size of those records (173 descriptions), names in the query (2.7) or overlap with the gold text (0.57 against 0.65). It is churn at the cutoff. The larger fact: 342 of 451 NovelHopQA dev queries are missed by both methods, and those have 4.9 gold chunks on average, so the strict rule (all chunks of a group in the top 10) dominates this dataset.

3. **Setup.** Saved v1 states, no rebuild. Dev selection hashed in `results/v2_steps/S1b/primary_S1b.json` (sha256 `83e6bf69…1ac8b`), pushed (commit d8e71bd) before the test numbers. S1 = commit a1cd608.

4. **Result.** Dev (difference from v1): no variant passes the keep rule; NovelHopQA stays at -0.67 under link strength, the query-adaptive weight and the wide grid (the same 3 queries), -2.0 under complementary credit and -6.7 under entity-first. Link strength at γ = 0.5 brings LooGLE dev to +0.0 and has the best dev mean (56.48 against S1's 56.44). Test, HR@10 (difference from v1; from S1):

| Variant | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE | Probe 1-3 live / frozen |
|---|---|---|---|---|---|
| S1 (reference) | 82.0 (**+3.5**) | 27.9 (+0.5) | 21.2 (+0.0) | 96.8 (-0.5) | 24.4 / 3.3 |
| + complementary credit | 81.8 (**+3.4**; -0.2) | 27.4 (+0.0; -0.5) | 20.6 (-0.7; -0.7) | 96.5 (-0.8; -0.3) | 24.4 / 3.3 |
| + link strength (γ 0.5) | 82.0 (**+3.5**; +0.0) | 27.9 (+0.5; +0.0) | 21.2 (+0.0; +0.0) | 96.8 (-0.5; +0.0) | 24.4 / 3.3 |
| + query-adaptive weight (1 / 0.5) | 82.1 (**+3.7**; +0.2) | 28.1 (+0.8; +0.2) | 21.2 (+0.0; +0.0) | 96.8 (-0.6; -0.1) | 24.4 / 3.3 |
| + entity-first (R 1) | 80.5 (+2.1; -1.4) | 27.1 (-0.2; -0.8) | 17.7 (**-3.5**; -3.5) | 96.3 (**-1.0**; -0.5) | 24.4 / 18.9 |
| S1, wider grid | same setting as S1 | | | | |
| learned fusion (added later, own hashed file) | 81.3 (**+2.9**; -0.6) | 26.3 (-1.1; **-1.6**) | 21.7 (+0.4; +0.4) | 96.4 (-0.9; -0.4) | 25.6 / 3.3 |

Live minus frozen stays within ±1 point on every variant and dataset except the query-adaptive weight on MuSiQue-32K against frozen with its own dev weights (+2.1); at the same weights it is -0.5. Complementary credit gives exactly +0.0 on all three datasets: its rankings do differ between live and frozen (377 of 621 MuSiQue-32K top 10s), but the hit flips cancel. Entity-first frozen reaches 18.9% on the probe: a record found by the query's name pulls in the gold chunk even with the frozen record, because the probe query names the record that holds form 2.

   **Learned fusion** (problem: S1's best weights sat on the grid edge; idea: fit the field weights with a logistic regression over per-field scores, one model pooled over the four datasets, C chosen by 5-fold cross-validation grouped by document; test: out-of-fold dev HR@10 under the keep rule). Out-of-fold dev: 82.8 / 23.9 / 21.1 / 93.9 (S1: 82.1 / 26.9 / 22.2 / 94.6); the model puts almost all weight on the S1 score (1.19) and a small negative weight on the summary (-0.20). Settings hashed in `results/v2_steps/S1b/primary_learned.json` (commit 5e71ebb) before the test run. A pointwise loss does not fit the strict hit rule (all chunks of a group in the top 10).

5. **Reading.** The NovelHopQA dev gap of S1 is three queries of cutoff churn, and no query-time change moves it; it is inside the noise of a 451-query dev set over 7 books. The variants change the real-data numbers by at most ±0.8 except entity-first, which hurts multi-chunk questions as expected. None changes the probe result, which is carried by the field scoring itself. The query-adaptive weight is the only variant with a positive sign everywhere on test, but too small to matter, and it was not selected by the dev rule.

6. **Decision.** No variant passes the keep rule; none becomes S1b. Each stays in the table as "not kept". S1 stays the base for S2 (Zeinab's decision), marked "dropped by the dev rule (-0.67 vs -0.5, 3 queries)".

7. **Cost.** No LLM call, no GPU. Dev grid: 810 settings x 4 datasets in about 2 minutes; test application about 75 s on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S1b/run_all.sh`. Code: `experiments/v2_steps/S1b/scripts/` (`flips.py`, `s1b.py`, `s1b_report.py`, `learned.py`); engine switches `comp` and `rec_scale` in `common/v2/scorer.py`. Results: `results/v2_steps/S1b/`. Cache: `/mnt/cache/taghavi/saadi_v2/runs/S1b/`.
