# SAADI v2: run report

Updated 18 Dec 2026, 23:10 (server time). Plan: the Google Doc "SAADI V2". This file replaces the plan document's "Progress log" and "Results table" sections during the run; it is rebuilt from the step files after every step.

Contents: [Progress log](#progress-log) · [Results table](#results-table) · [Step reports](#step-reports)

## Progress log

| Date and time | Step | Status | What was done and what was found | Next |
|---|---|---|---|---|
| 18 Dec 2026 | Plan | Written | The plan and the agent prompt were written. No experiment has run yet. | Input check, then S0. |
| 18 Dec 2026, 22:30 | Inputs + S0 | Done | All inputs found (v1 states x4, probe states run 0 and 1b, 3,184 of 3,184 run 1b raw replies, CR contexts x4, E2b list). Study venv was gone: rebuilt in /mnt/cache/taghavi/saadi_v2/venv. S0: v1 reproduces the paper hit for hit on all 4 datasets; test split v1 HR@10 M 78.4, Q 27.4, N 21.2; live minus frozen 0 everywhere; probe cells 1-3: v1 3.3%, p1b 5.6%. | S1: per-word field scoring (BM25F), dev grid, primary.json before any test number. |
| 18 Dec 2026, 22:45 | Reporting | Changed | The Google Doc cannot be written from the server (no signed-in account). By Zeinab's decision, results/v2_steps/REPORT.md on GitHub replaces the doc's "Progress log" and "Results table" from now on; it is rebuilt after every step. Open points sent to Zeinab: LooGLE state is 500-token (plan says 100); NovelHopQA has queries for 16 of 18 books (dev 7, test 9); GPUs now 0-3 only, so S5 and S6 run one after the other. | S1. |
| 18 Dec 2026, 22:55 | S1 | Done, waiting for a decision | BM25F field scoring. The plan's first design fails on dev (saved v1 records are uncapped, up to 298 descriptions); with best-description items and text idf (dev-chosen): test M 82.0 (+3.5), Q 27.9 (+0.5), N 21.2 (+0.0), LooGLE -0.5; tied with CR as a field; live minus frozen about 0. Probe (p1b): 24.4% live vs 3.3% frozen (p < 0.001). Dev keep rule: DROP (NovelHopQA -0.67, limit -0.5). | Zeinab: S2 on top of v1 (rule) or of S1 (plan's S4 setting)? |
| 18 Dec 2026, 23:05 | Decision | Taken | Zeinab: S2 on S1 scoring; S1 stays "dropped by the dev rule (-0.67 vs -0.5, 3 queries)". Because both bases are cheap, S2 runs on both v1 fusion and S1 (2x2). Working mode from now on: decide routine choices, log them here, stop only for rebuilds, a second look at test, deletions and S4. | NovelHopQA dev flips between v1 and S1, then S1b fixes on dev, then S2. |
| 18 Dec 2026, 23:10 | S1b | Done | NovelHopQA gap = churn at the cutoff (9 lost at v1 ranks 7-10, 6 gained, 6 books; no shared trait); 342 of 451 dev queries missed by both (4.9 gold chunks each, strict rule). 5 query-time variants on dev (complementary credit, link strength, query-adaptive weight, entity-first, wide grid): none passes the keep rule; NovelHopQA stays -0.67 (same 3 queries); test changes within ±0.8 except entity-first (N -3.5). Decision: no S1b; S1 stays base for S2. | S2: one hop at query time, on v1 and on S1 (2x2), with the BM25 + RM3 control. |

## Results table

Main deliverable of the v2 step run (plan: "Results table"). BM25, **test split**, HR@10 in %
(strict rule of the paper). Each cell: value, then in brackets the difference from the row named
in "vs" with its 95% interval (paired bootstrap, 10,000 resamples, seed 42; documents resampled on
real data, personas on the probe). **Bold**: the interval excludes zero. Probe = bridge probe,
cells 1-3, 90 personas (development set for the memory; never used to choose a setting).
Live minus frozen: same scoring with final records against records as of each chunk's step, on the
test split, per dataset (M = MuSiQue-32K, Q = QASPER-64K, N = NovelHopQA).
Rendered from table_rows.json by experiments/v2_steps/common/v2/table.py; do not edit by hand.


| Step | Change | vs | MuSiQue-32K | QASPER-64K | NovelHopQA | Alias-swap | Probe (cells 1-3) | Live minus frozen | Calls per chunk | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 | v1, published |  | 78.4 | 27.4 | 21.2 |  | 3.3 | M -0.3 [-1.0, +0.3] / Q +0.1 [-0.8, +0.8] / N +0.0 [-0.9, +0.8] | at most 1.25 | reference |
| S0 | p1b ledger | v1 (probe) | no state | no state | no state |  | 5.6 | probe +2.2 [-2.2, +6.7] | same as v1 | reference |
| S1 | Per-word field scoring | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.2]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.5 [-1.1, +0.0] / Q +0.2 [-0.3, +0.9] / N -0.4 [-2.1, +1.3] / probe +21.1 | same as v1 (query time only) | drop (dev: above v1 on 2 of 4, worst -0.67) |
| S1 (variant) | Field scoring, plan's first design (all descriptions in one field, idf over all fields) | v1 | 81.5 (+3.1 [+0.0, +5.8]) | 25.2 (**-2.1 [-3.8, -0.3]**) | 16.2 (**-5.0 [-7.3, -3.3]**) |  |  |  |  | drop (dev: NovelHopQA -7.9) |
| S1b (variant) | S1 + complementary credit | v1 | 81.8 (**+3.4 [+0.5, +5.9]**) | 27.4 (+0.0 [-1.4, +1.4]) | 20.6 (-0.7 [-2.3, +0.7]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +0.0 / Q +0.0 / N +0.0 | same as v1 | not kept (dev: NovelHopQA -2.00) |
| S1b (variant) | S1 + link strength | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.3]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.6 / Q +0.0 / N +0.0 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| S1b (variant) | S1 + query-adaptive memory weight | v1 | 82.1 (**+3.7 [+1.0, +6.0]**) | 28.1 (+0.8 [-0.8, +2.3]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +2.1 / Q +1.0 / N -0.2 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| S1b (variant) | S1 + entity-first ranking | v1 | 80.5 (+2.1 [-0.3, +4.6]) | 27.1 (-0.2 [-1.8, +1.4]) | 17.7 (**-3.5 [-6.5, -0.7]**) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +0.0 / Q +0.3 / N +1.1 | same as v1 | not kept (dev: NovelHopQA -6.65) |
| S1b (variant) | S1 + S1 on a wider weight grid | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.2]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.3 / Q -0.1 / N -0.2 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| control | BM25 (chunk text) | v1 | 75.4 (**-3.1 [-5.7, -0.5]**) | 22.7 (**-4.6 [-6.5, -2.6]**) | 20.1 (-1.1 [-2.1, +0.0]) |  | 3.3 |  | 0 | control |
| control | S1 scoring, frozen records (own dev weights) | v1 | 80.0 (+1.6 [-0.6, +3.7]) | 27.3 (-0.1 [-1.6, +1.3]) | 21.7 (+0.4 [-0.9, +1.8]) |  | 3.3 |  |  | control |
| control | Summary-only (text + level-1 summary, summary_only_idftext) | v1 | 81.0 (+2.6 [-0.3, +5.4]) | 26.1 (-1.3 [-3.1, +0.6]) | 19.7 (**-1.5 [-2.5, -0.6]**) |  | 3.3 |  |  | control |
| control | Contextual Retrieval, standard (context + chunk, one field) | v1 | 81.6 (**+3.2 [+1.0, +5.3]**) | 27.5 (+0.1 [-2.1, +2.3]) | 22.3 (+1.1 [-0.7, +3.4]) |  | not built |  | 1 per chunk (whole document in the prompt) | control |
| control | Contextual Retrieval, context as a field (cr_field) | v1 | 82.1 (**+3.7 [+1.6, +5.8]**) | 27.6 (+0.2 [-1.9, +2.4]) | 22.5 (+1.3 [-0.4, +3.5]) |  | not built |  |  | control |
| control | Reciprocal rank fusion of v1's three channels | v1 | 79.5 (+1.1 [-1.4, +3.5]) | 28.2 (+0.9 [-0.8, +2.5]) | 19.7 (-1.5 [-3.9, +0.7]) |  | 3.3 |  |  | control |

### One sentence per step

- **S0, v1, published.** The saved v1 states reproduce the paper's full-set HR@10 hit for hit on all four datasets; on the test split v1 is MuSiQue-32K 78.4, QASPER-64K 27.4, NovelHopQA 21.2, live and frozen records are indistinguishable, and on the probe live HR@10 is 3% (cells 1-3).
- **S0, p1b ledger.** The candidate-first ledger was built on the 10 probe books only (no real-data state exists); on the probe it gives live HR@10 6% against 3% frozen in cells 1-3 under the v1 fusion.
- **S1, Per-word field scoring.** Scoring each chunk as one BM25F document (text, record names, best record description, level-1 summary; idf from the text) lifts the probe from 5.6% to 24.4% (frozen 3.3%) and MuSiQue-32K by +3.5, but ties Contextual Retrieval on real data, live minus frozen stays about 0, and it misses the dev keep rule by 0.17 points on NovelHopQA, so it is dropped by the rule.
- **S1 (variant), Field scoring, plan's first design (all descriptions in one field, idf over all fields).** The plan's first design (all descriptions in one field, idf over every field) fails because saved v1 records hold up to 298 descriptions: NovelHopQA -5.0.

### Notes

- S0 p1b ledger: p1b ledger and v1 probe numbers use different states (modified books rebuilt per profile), so their probe cells are not a paired comparison.

## Step reports

### S0 report: baseline and guards

Source: [S0_REPORT.md](S0_REPORT.md)

1. **What changed.** Nothing in the method. S0 writes the dev/test split, a compact state with the frozen-records view of every saved state, and one scoring engine (BM25F over fields, every later step a flag), and checks that the saved v1 states reproduce the paper.

2. **Expected movement (written before the run).** v1 BM25 HR@10 on the full sets equals the paper to the hit: LooGLE 96.5, MuSiQue-32K 77.7, QASPER-64K 26.1, NovelHopQA 22.0. The engine's text-only score equals the repository's text channel on every query. On the test split, v1 live minus frozen is within ±0.5 points with every interval crossing zero. Probe, cells 1 to 3: v1 live HR@10 about 3%, p1b ledger about 6%.

3. **Setup.** States: the paper's saved v1 caches of LooGLE (500-token), MuSiQue-32K and QASPER-64K (100-token) and NovelHopQA (500-token), Qwen3-30B-A3B-Instruct-2507; the probe builds of run 0 (`probe_v1`) and run 1b (`probe_p1b`, profile p1b_ledger). Split: `results/v2_steps/splits/` (seeded hash by document, 30% dev; NovelHopQA dev = the books outside the probe). Test documents (queries): MuSiQue-32K 31 (621), QASPER-64K 16 (932), NovelHopQA 9 (457), LooGLE 73 (1,205). Code at commit of this report (S0 commit on `fix/notebook-key-and-install`).

4. **Result.** Test split, HR@10. Detail tables, including HR@5, MRR@10 and dev: `results/v2_steps/S0/numbers.md`.

| Row | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE (no-damage line) | Probe cells 1-3 |
|---|---|---|---|---|---|
| v1, published | 78.4 | 27.4 | 21.2 | 97.3 | 3.3 (v1 state) |
| p1b ledger | no state | no state | no state | no state | 5.6 (p1b state) |
| v1 frozen records | 78.7 | 27.3 | 21.2 | 97.3 | 2.2 / 3.3 |
| BM25 (control) | 75.4 (**-3.1**) | 22.7 (**-4.6**) | 20.1 (-1.1) | 96.3 | 3.3 / 3.3 |
| Contextual Retrieval (control) | 81.6 (**+3.2**) | 27.5 (+0.1) | 22.3 (+1.1) | 96.9 | not built |

Guards: full-set v1 HR@10 equals the paper hit for hit (699/699, 348/348, 200/200, 1,767/1,767), and every saved top 10 was reproduced (4,973 of 4,973). The engine's text-only score gives the repository's text-channel ranking on every query (4,973 real, 480 probe). Live minus frozen on the test split: M -0.3 [-1.0, +0.3], Q +0.1 [-0.8, +0.8], N +0.0 [-0.9, +0.8]; on the November bridge-query list (test): M +0.0, Q +0.6, N +0.4, all intervals touching or crossing zero. Probe values equal the saved run values in every cell; cell 5 stays at 0.

5. **Reading.** The baseline holds exactly, and the split does not move the picture. v1 beats BM25 on the test split for MuSiQue-32K and QASPER-64K. Contextual Retrieval is ahead of v1 on MuSiQue-32K (+3.2, interval above zero) and tied elsewhere. The stateful part is still zero: live and frozen records give the same HR@10, also on the bridge queries. Expected and observed agree on every point.

6. **Decision.** Reference rows. Nothing to keep or drop.

7. **Cost.** No LLM call and no GPU. About 2 minutes of CPU for the whole step on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S0/run_all.sh` (seed 42; CPU only). Code: `experiments/v2_steps/common/v2/` (registry, splits, state, scorer, v1, evalx, metrics, table, manifest) and `experiments/v2_steps/S0/scripts/`. Outputs: `results/v2_steps/splits/*.json`, `results/v2_steps/S0/` (inputs, repro, engine, numbers), `TABLE.md`. Cache (see MANIFEST.md): `/mnt/cache/taghavi/saadi_v2/states/<state>/`, `/mnt/cache/taghavi/saadi_v2/runs/S0/`.

### S1 report: per-word field scoring (BM25F)

Source: [S1_REPORT.md](S1_REPORT.md)

1. **What changed.** The three channel scores of v1 (text, best record, level-1 summary), z-normalized and added with fixed weights, are replaced by one BM25F score per chunk: four fields (chunk text, record names and aliases, record descriptions, level-1 summary), scored once per linked record, best record kept. A word that only the memory holds now earns full per-word credit through the shared saturation, and its idf counts every chunk it reaches through a record.

2. **Expected movement (written before the run).** From the plan: probe live HR@10 from 6% to 15-25% (p1b state, cells 1-3), frozen at or below 5%. Real data, test split: +0.5 to +1.5 HR@10 over v1 on MuSiQue-32K and QASPER-64K; NovelHopQA within ±1; LooGLE within 0.3. My own expectation, from the S0 dev numbers: Contextual Retrieval stays ahead on MuSiQue-32K; live minus frozen stays within ±0.5 on real data, because later record updates are rare where queries need them (E2b); summary-only already captures most of the gain over BM25 on QASPER-64K.

   **Selection rule (fixed before the run).** All settings are chosen on the dev split only, once, as one set for all four real datasets: maximize the mean dev HR@10 over MuSiQue-32K, QASPER-64K, NovelHopQA and LooGLE; ties go to the higher mean dev MRR@10, then to the smaller sum of weights. Grids: w_text = 1; w_name ∈ {0.5, 1, 2}, w_desc ∈ {0.25, 0.5, 1}, w_sum ∈ {0.15, 0.3, 0.6}. Every control gets its own search with the same rule: frozen records (same grid), summary-only (w_sum grid), Contextual Retrieval with the context as a field (w_ctx ∈ {0.25, 0.5, 1, 2}), reciprocal rank fusion of v1's three channels (k = 60, memory weight ∈ {0.5, 1, 2}, summary weight ∈ {0.15, 0.3, 0.6}). The v1 fusion and Contextual Retrieval in its standard form have no free setting. Keep rule (plan): on dev, S1 HR@10 above the v1 fusion on at least two datasets and not more than 0.5 below it on any of the four. The chosen settings are written to `primary.json`, hashed and pushed before any test number is computed.

3. **Setup.** States: the saved v1 caches (real data, no rebuild) and the probe builds of run 0 and run 1b. Split: `results/v2_steps/splits/`. Settings chosen on dev only and hashed in `results/v2_steps/primary.json` (sha256 `e9a96af7…1425626a`, pushed in commit 282c445 before any test number). Commit of this report: the S1 commit on `fix/notebook-key-and-install`.

   **Design change made on dev (my freedom on the field design).** The plan's first design (all descriptions of a record in one field, idf over every field) failed on dev: NovelHopQA 14.9 against 22.8 for v1. Cause: the saved v1 memory is not capped at 5 descriptions (the loader merges every step's records), so records of main characters hold up to 298 descriptions and reach up to 262 of 729 chunks; one field then contains almost every word, and the plan's df rule gives names like "dolly" a df of 687 of 729 chunks. Two switches were added and searched on dev like everything else: `item` (the desc field is the record's best single description, chosen by its own BM25 score, the unit v1 scores) and `idftext` (df from the chunk text only). The dev rule picked `item + idftext`, with weights name 1, desc 0.25, summary 0.6. The draft `primary.json` of the plan design is kept in `results/v2_steps/S1/` (no test number was computed with it).

4. **Result.** Test split, HR@10, difference from the v1 fusion [95% interval, documents resampled]. Full tables: `results/v2_steps/S1/numbers.md`.

| Row | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE (no damage) | Probe 1-3 (p1b) |
|---|---|---|---|---|---|
| **S1, field scoring (item + idftext)** | 82.0 (**+3.5** [+0.8, +5.9]) | 27.9 (+0.5 [-1.1, +2.2]) | 21.2 (+0.0 [-1.7, +2.0]) | 96.8 (-0.5 [-1.2, +0.3]) | 24.4 (**+18.9**, p < 0.01) |
| S1, plan design | 81.5 (+3.1) | 25.2 (**-2.1**) | 16.2 (**-5.0**) | 95.4 (**-1.9**) | |
| frozen records, own weights / S1 weights | 80.0 / 82.4 | 27.3 / 27.7 | 21.7 / 21.9 | 96.9 / 96.8 | 3.3 / 3.3 |
| summary-only | 81.0 (+2.6) | 26.1 (-1.3) | 19.7 (**-1.5**) | 96.3 (**-1.1**) | |
| CR, context as a field | 82.1 (**+3.7**) | 27.6 (+0.2) | 22.5 (+1.3) | 96.8 (-0.5) | not built |
| CR, standard | 81.6 (**+3.2**) | 27.5 (+0.1) | 22.3 (+1.1) | 96.9 (-0.4) | not built |
| RRF of v1 channels | 79.5 (+1.1) | 28.2 (+0.9) | 19.7 (-1.5) | 84.1 (**-13.3**) | |
| v1 fusion | 78.4 | 27.4 | 21.2 | 97.3 | 5.6 |
| BM25 | 75.4 | 22.7 | 20.1 | 96.3 | 3.3 |

Live minus frozen under S1 scoring, test (smaller of the two gaps): M -0.5 [-1.1, +0.0], Q +0.2 [-0.3, +0.9], N -0.4 [-2.1, +1.3]; on the November bridge list M -0.8, Q +0.9 [+0.0, +2.0], N +0.0. Probe (p1b state): cells 1-3 live 24.4% against frozen 3.3% (+21.1, McNemar p < 0.001); cells 6-8 26.7% against 3.3%; cell 4 (reveal before the gold) 16.7% live and frozen; cell 5 (no reveal) 0 of 30. On the run 0 state S1 changes nothing (3.3%): the links are not there to use.

5. **Reading.** Per-word field scoring is what turns the ledger's links into retrieval: on the probe, S1 lifts the p1b state from 5.6% to 24.4% while frozen records stay at 3.3%, exactly the plan's prediction, and the gain needs both the ledger (no gain on the run 0 state) and the late records (frozen gets none). On real data S1 is as good as the best control and no better: +3.5 over v1 on MuSiQue-32K, flat elsewhere, tied with Contextual Retrieval as a field, and its gain comes from scoring, not state, since frozen records at the same weights do as well (live minus frozen about 0, as in E2). The plan's first field design fails because the saved v1 records are uncapped; scoring descriptions as items and taking idf from the text fixes it. The best dev weights lie on the grid edges (desc 0.25 lowest, summary 0.6 highest), so a wider grid might help, but was not searched.

6. **Decision.** By the plan's rule, **drop**: on dev S1 is above v1 on MuSiQue-32K (+6.1) and QASPER-64K (+3.7) but 0.67 below on NovelHopQA (limit 0.5; 3 of 451 queries) and 0.1 below on LooGLE. The test split, computed after the decision, does not show that loss (NovelHopQA +0.0). The decision is not changed by test numbers. Open question for Zeinab: S2 and the S4 decision are defined on top of S1 scoring (plan, S4: "S1 scoring with dev weights, S2 on").

7. **Cost.** No LLM call, no GPU, no rebuild; query time only. Dev grid (239 settings x 4 datasets) about 30 s, application to all states about 35 s on 40 CPU cores.

8. **Files and command.** `bash experiments/v2_steps/S1/run_all.sh` (seed 42, CPU only). Code: `experiments/v2_steps/S1/scripts/s1.py`, `s1_report.py`, engine `experiments/v2_steps/common/v2/scorer.py` (switches `desc_mode`, `idf_fields`). Results: `results/v2_steps/primary.json` (+ `.sha256`), `results/v2_steps/S1/` (dev grid, numbers, the archived plan-design draft). Cache: `/mnt/cache/taghavi/saadi_v2/runs/S1/` (MANIFEST.md).

### S1b report: query-time variants of S1 (attempt to fix the NovelHopQA dev gap)

Source: [S1b_REPORT.md](S1b_REPORT.md)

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

Live minus frozen stays within ±1 point on every variant and dataset except the query-adaptive weight on MuSiQue-32K against frozen with its own dev weights (+2.1); at the same weights it is -0.5. Complementary credit gives exactly +0.0 on all three datasets: its rankings do differ between live and frozen (377 of 621 MuSiQue-32K top 10s), but the hit flips cancel. Entity-first frozen reaches 18.9% on the probe: a record found by the query's name pulls in the gold chunk even with the frozen record, because the probe query names the record that holds form 2.

5. **Reading.** The NovelHopQA dev gap of S1 is three queries of cutoff churn, and no query-time change moves it; it is inside the noise of a 451-query dev set over 7 books. The variants change the real-data numbers by at most ±0.8 except entity-first, which hurts multi-chunk questions as expected. None changes the probe result, which is carried by the field scoring itself. The query-adaptive weight is the only variant with a positive sign everywhere on test, but too small to matter, and it was not selected by the dev rule.

6. **Decision.** No variant passes the keep rule; none becomes S1b. Each stays in the table as "not kept". S1 stays the base for S2 (Zeinab's decision), marked "dropped by the dev rule (-0.67 vs -0.5, 3 queries)".

7. **Cost.** No LLM call, no GPU. Dev grid: 810 settings x 4 datasets in about 2 minutes; test application about 75 s on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S1b/run_all.sh`. Code: `experiments/v2_steps/S1b/scripts/` (`flips.py`, `s1b.py`, `s1b_report.py`); engine switches `comp` and `rec_scale` in `common/v2/scorer.py`. Results: `results/v2_steps/S1b/`. Cache: `/mnt/cache/taghavi/saadi_v2/runs/S1b/`.

