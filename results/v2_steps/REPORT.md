# SAADI v2: run report

Updated 18 Dec 2026, 22:44 (server time). Plan: the Google Doc "SAADI V2". This file replaces the plan document's "Progress log" and "Results table" sections during the run; it is rebuilt from the step files after every step.

Contents: [Progress log](#progress-log) · [Results table](#results-table) · [Step reports](#step-reports)

## Progress log

| Date and time | Step | Status | What was done and what was found | Next |
|---|---|---|---|---|
| 18 Dec 2026 | Plan | Written | The plan and the agent prompt were written. No experiment has run yet. | Input check, then S0. |
| 18 Dec 2026, 22:30 | Inputs + S0 | Done | All inputs found (v1 states x4, probe states run 0 and 1b, 3,184 of 3,184 run 1b raw replies, CR contexts x4, E2b list). Study venv was gone: rebuilt in /mnt/cache/taghavi/saadi_v2/venv. S0: v1 reproduces the paper hit for hit on all 4 datasets; test split v1 HR@10 M 78.4, Q 27.4, N 21.2; live minus frozen 0 everywhere; probe cells 1-3: v1 3.3%, p1b 5.6%. | S1: per-word field scoring (BM25F), dev grid, primary.json before any test number. |
| 18 Dec 2026, 22:45 | Reporting | Changed | The Google Doc cannot be written from the server (no signed-in account). By Zeinab's decision, results/v2_steps/REPORT.md on GitHub replaces the doc's "Progress log" and "Results table" from now on; it is rebuilt after every step. Open points sent to Zeinab: LooGLE state is 500-token (plan says 100); NovelHopQA has queries for 16 of 18 books (dev 7, test 9); GPUs now 0-3 only, so S5 and S6 run one after the other. | S1. |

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
| control | BM25 (chunk text) | v1 | 75.4 (**-3.1 [-5.7, -0.5]**) | 22.7 (**-4.6 [-6.5, -2.6]**) | 20.1 (-1.1 [-2.1, +0.0]) |  | 3.3 |  | 0 | control |
| control | Contextual Retrieval, standard (context + chunk, one field) | v1 | 81.6 (**+3.2 [+1.0, +5.3]**) | 27.5 (+0.1 [-2.1, +2.3]) | 22.3 (+1.1 [-0.7, +3.4]) |  | not built |  | 1 per chunk (whole document in the prompt) | control |

### One sentence per step

- **S0, v1, published.** The saved v1 states reproduce the paper's full-set HR@10 hit for hit on all four datasets; on the test split v1 is MuSiQue-32K 78.4, QASPER-64K 27.4, NovelHopQA 21.2, live and frozen records are indistinguishable, and on the probe live HR@10 is 3% (cells 1-3).
- **S0, p1b ledger.** The candidate-first ledger was built on the 10 probe books only (no real-data state exists); on the probe it gives live HR@10 6% against 3% frozen in cells 1-3 under the v1 fusion.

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

