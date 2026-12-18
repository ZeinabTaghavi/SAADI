# SAADI v2: results table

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

## One sentence per step

- **S0, v1, published.** The saved v1 states reproduce the paper's full-set HR@10 hit for hit on all four datasets; on the test split v1 is MuSiQue-32K 78.4, QASPER-64K 27.4, NovelHopQA 21.2, live and frozen records are indistinguishable, and on the probe live HR@10 is 3% (cells 1-3).
- **S0, p1b ledger.** The candidate-first ledger was built on the 10 probe books only (no real-data state exists); on the probe it gives live HR@10 6% against 3% frozen in cells 1-3 under the v1 fusion.

## Notes

- S0 p1b ledger: p1b ledger and v1 probe numbers use different states (modified books rebuilt per profile), so their probe cells are not a paired comparison.
