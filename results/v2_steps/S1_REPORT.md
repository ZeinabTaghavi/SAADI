# S1 report: per-word field scoring (BM25F)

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
