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
| S0 | v1, published |  | 78.4 | 27.4 | 21.2 | 19.9 (drop **+2.1 [+0.7, +3.7]**) | 3.3 | M -0.3 [-1.0, +0.3] / Q +0.1 [-0.8, +0.8] / N +0.0 [-0.9, +0.8] | at most 1.25 | reference |
| S0 | p1b ledger | v1 (probe) | no state | no state | no state | 19.9 (drop **+3.8 [+1.4, +7.5]**, probe build) | 5.6 | probe +2.2 [-2.2, +6.7] | same as v1 | reference |
| S1 | Per-word field scoring | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.2]) | 21.2 (+0.0 [-1.7, +2.0]) | 19.6 (drop **+2.4 [+0.6, +5.2]**) | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.5 [-1.1, +0.0] / Q +0.2 [-0.3, +0.9] / N -0.4 [-2.1, +1.3] / probe +21.1 | same as v1 (query time only) | drop (dev: above v1 on 2 of 4, worst -0.67) |
| S1 (variant) | Field scoring, plan's first design (all descriptions in one field, idf over all fields) | v1 | 81.5 (+3.1 [+0.0, +5.8]) | 25.2 (**-2.1 [-3.8, -0.3]**) | 16.2 (**-5.0 [-7.3, -3.3]**) |  |  |  |  | drop (dev: NovelHopQA -7.9) |
| S1b (variant) | S1 + complementary credit | v1 | 81.8 (**+3.4 [+0.5, +5.9]**) | 27.4 (+0.0 [-1.4, +1.4]) | 20.6 (-0.7 [-2.3, +0.7]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +0.0 / Q +0.0 / N +0.0 | same as v1 | not kept (dev: NovelHopQA -2.00) |
| S1b (variant) | S1 + link strength | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.3]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.6 / Q +0.0 / N +0.0 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| S1b (variant) | S1 + query-adaptive memory weight | v1 | 82.1 (**+3.7 [+1.0, +6.0]**) | 28.1 (+0.8 [-0.8, +2.3]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +2.1 / Q +1.0 / N -0.2 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| S1b (variant) | S1 + entity-first ranking | v1 | 80.5 (+2.1 [-0.3, +4.6]) | 27.1 (-0.2 [-1.8, +1.4]) | 17.7 (**-3.5 [-6.5, -0.7]**) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M +0.0 / Q +0.3 / N +1.1 | same as v1 | not kept (dev: NovelHopQA -6.65) |
| S1b (variant) | S1 + S1 on a wider weight grid | v1 | 82.0 (**+3.5 [+0.8, +5.9]**) | 27.9 (+0.5 [-1.1, +2.2]) | 21.2 (+0.0 [-1.7, +2.0]) |  | 24.4 (**+18.9 [+11.1, +27.8]**) | M -0.3 / Q -0.1 / N -0.2 | same as v1 | not kept (dev: NovelHopQA -0.67) |
| S1b (variant) | S1 fields + learned fusion (logistic regression, dev CV grouped by document) | v1 | 81.3 (**+2.9 [+0.2, +5.2]**) | 26.3 (-1.1 [-2.4, +0.2]) | 21.7 (+0.4 [-1.4, +2.3]) |  | 25.6 (**+20.0 [+11.1, +28.9]**) | M -0.2 / Q +0.4 / N +0.0 | same as v1 | not kept (dev out-of-fold: N -1.77, LooGLE -0.80) |
| S2 | + one hop through the memory (on S1) | S1 (base) | 82.0 (+0.0 [-1.6, +1.6]) | 28.2 (+0.3 [-0.6, +1.3]) | 20.6 (-0.7 [-2.0, +0.6]) | 19.9 (drop +0.7 [+0.0, +2.0]) | 42.2 (**+17.8 [+10.0, +25.6]**) | M -0.3 [-1.5, +0.8] / Q +1.0 [-0.1, +2.0] / N -1.1 [-2.2, +0.0] / probe +38.9 | same as v1 (query time only) | keep by the plan's rule (dev: beats BM25 + RM3 on MuSiQue-32K); costs about 1 point against S1 on real dev data |
| S2 (2x2) | + one hop on v1 fusion (names at weight 1) | v1 | 77.5 (-1.0 [-3.4, +1.3]) | 22.0 (**-5.4 [-7.7, -3.0]**) | 17.1 (**-4.2 [-7.9, -1.1]**) |  | 53.3 |  |  | information (2x2) |
| S2b (variant) | + gated hop: pivots linked to <= 5 chunks, <= 4 names, own forms and names in its descriptions | S1 (base) | 82.6 (+0.6 [-0.8, +2.1]) | 27.6 (-0.3 [-1.3, +0.6]) | 21.4 (+0.2 [-0.5, +0.9]) | 19.6 (drop **+2.4 [+0.6, +5.2]**) | 38.9 (**+14.4 [+7.8, +22.2]**) | M +0.3 / Q +0.6 / N +0.0 / probe +35.6 | same as v1 (query time only) | keep by its dev rule (dev mean 57.0 vs S1 56.4, S2 55.6); not the plan's primary |
| T2 | Real reveal corpus: DetectiveQA clue retrieval (dev gate, 8 novels) | S1 frozen (same build) |  |  |  |  |  | DetectiveQA dev clue recall@10: live - frozen +0.1 [-1.4, +2.1]; oracle - frozen +2.2 [+0.2, +5.0] | 1 build of 1,048 chunks (dev only) | gate failed (oracle +2.2 < +3.0); no test build |
| T3 (target 3, variant) | S1 + RM3 + gated hop (S2b) in one query (RM3 from the plain S1 ranking) | S1 + RM3 (control) | 83.4 (+0.8 [-0.3, +2.0]) | 29.1 (-0.5 [-1.7, +0.4]) | 21.4 (+0.2 [-0.7, +1.2]) |  | not run | not run (query-time stack; hop part as S2b) | same as v1 (query time only) | not adopted on dev (QASPER dev -1.0 [-2.7, +0.3] vs S1 + RM3, under the -1.0 margin); test printed once |
| T6 | S1 + RM3 against CR + RM3 (memory against CR, both with RM3) | CR + RM3 (control) | 82.6 (+0.3 [-2.4, +2.8]) | 29.6 (+0.0 [-2.1, +2.1]) | 21.2 (-1.3 [-3.7, +1.2]) |  |  |  |  | tie: no dataset ahead |
| control | BM25 (chunk text) | v1 | 75.4 (**-3.1 [-5.7, -0.5]**) | 22.7 (**-4.6 [-6.5, -2.6]**) | 20.1 (-1.1 [-2.1, +0.0]) | 19.2 (drop +1.4 [+0.0, +5.3]) | 3.3 |  | 0 | control |
| control | S1 scoring, frozen records (own dev weights) | v1 | 80.0 (+1.6 [-0.6, +3.7]) | 27.3 (-0.1 [-1.6, +1.3]) | 21.7 (+0.4 [-0.9, +1.8]) | 19.6 (drop **+3.5 [+1.5, +7.1]**) | 3.3 |  |  | control |
| control | Summary-only (text + level-1 summary, summary_only_idftext) | v1 | 81.0 (+2.6 [-0.3, +5.4]) | 26.1 (-1.3 [-3.1, +0.6]) | 19.7 (**-1.5 [-2.5, -0.6]**) |  | 3.3 |  |  | control |
| control | BM25 + RM3 (text, 8 terms) | v1 | 75.0 (**-3.4 [-6.4, -0.7]**) | 24.6 (**-2.8 [-4.4, -0.9]**) | 20.6 (-0.7 [-1.9, +0.6]) | 19.2 (drop +1.7 [+0.0, +5.4]) | 3.3 |  | 0 | control |
| control | S1 + RM3 (8 terms) | v1 | 82.6 (**+4.2 [+1.3, +6.6]**) | 29.6 (**+2.3 [+0.4, +4.0]**) | 21.2 (+0.0 [-1.6, +1.6]) | 19.9 (drop **+2.4 [+0.6, +4.9]**) | 24.4 |  | 0 | control |
| control | Contextual Retrieval, standard (context + chunk, one field) | v1 | 81.6 (**+3.2 [+1.0, +5.3]**) | 27.5 (+0.1 [-2.1, +2.3]) | 22.3 (+1.1 [-0.7, +3.4]) | 20.3 (drop **+2.8 [+1.0, +5.7]**) | not built |  | 1 per chunk (whole document in the prompt) | control |
| control | Contextual Retrieval + RM3 (8 terms, λ 0.5, no tuning) | v1 | 82.3 (**+3.9 [+1.3, +6.3]**) | 29.6 (+2.3 [-0.2, +4.7]) | 22.5 (+1.3 [-0.5, +3.6]) |  |  |  | CR's calls (one per chunk, whole document cached) | control |
| control | Contextual Retrieval, context as a field (cr_field) | v1 | 82.1 (**+3.7 [+1.6, +5.8]**) | 27.6 (+0.2 [-1.9, +2.4]) | 22.5 (+1.3 [-0.4, +3.5]) |  | not built |  |  | control |
| control | Reciprocal rank fusion of v1's three channels | v1 | 79.5 (+1.1 [-1.4, +3.5]) | 28.2 (+0.9 [-0.8, +2.5]) | 19.7 (-1.5 [-3.9, +0.7]) |  | 3.3 |  |  | control |

## One sentence per step

- **S0, v1, published.** The saved v1 states reproduce the paper's full-set HR@10 hit for hit on all four datasets; on the test split v1 is MuSiQue-32K 78.4, QASPER-64K 27.4, NovelHopQA 21.2, live and frozen records are indistinguishable, and on the probe live HR@10 is 3% (cells 1-3).
- **S0, p1b ledger.** The candidate-first ledger was built on the 10 probe books only (no real-data state exists); on the probe it gives live HR@10 6% against 3% frozen in cells 1-3 under the v1 fusion.
- **S1, Per-word field scoring.** Scoring each chunk as one BM25F document (text, record names, best record description, level-1 summary; idf from the text) lifts the probe from 5.6% to 24.4% (frozen 3.3%) and MuSiQue-32K by +3.5, but ties Contextual Retrieval on real data, live minus frozen stays about 0, and it misses the dev keep rule by 0.17 points on NovelHopQA, so it is dropped by the rule.
- **S1 (variant), Field scoring, plan's first design (all descriptions in one field, idf over all fields).** The plan's first design (all descriptions in one field, idf over every field) fails because saved v1 records hold up to 298 descriptions: NovelHopQA -5.0.
- **S1b (variant), S1 + complementary credit.** Letting record fields score only query words the chunk text does not match costs 2 points on NovelHopQA dev and does not help on test (MuSiQue-32K -0.2, QASPER-64K -0.5 vs S1).
- **S1b (variant), S1 + link strength.** Scaling the record fields of chunks that do not name the record (γ 0.5) leaves every test number equal to S1; the NovelHopQA dev gap stays at the same 3 queries.
- **S1b (variant), S1 + query-adaptive memory weight.** Giving the memory more weight when the query names a ledger record moves test by at most +0.2 over S1 and does not close the dev gap.
- **S1b (variant), S1 + entity-first ranking.** Ranking chunks of the best-matching record first hurts multi-chunk questions (NovelHopQA test -3.5 vs v1) and was dropped on dev.
- **S1b (variant), S1 + S1 on a wider weight grid.** A wider weight grid selects S1's own weights again, so S1's edge-of-grid optimum is not an artefact of the grid.
- **S1b (variant), S1 fields + learned fusion (logistic regression, dev CV grouped by document).** A logistic model over the per-field scores, fit on dev with folds grouped by document, puts nearly all weight on the S1 score and does worse than S1's grid on dev (mean 55.4 vs 56.4) and on QASPER-64K test (-1.6).
- **S2, + one hop through the memory (on S1).** Adding up to 8 names reached through records named in the query (weight 0.25) lifts the probe from 24.4% to 42.2% (frozen hop 3.3%) and recovers 26 of the 39 wrong-direction joins, but is neutral on real data (+0.0 / +0.3 / -0.7) and loses to S1 + RM3 there.
- **S2 (2x2), + one hop on v1 fusion (names at weight 1).** On v1 fusion the same hop helps the probe even more (53%) but costs 4 to 5 points on QASPER-64K and NovelHopQA, because v1 can only add the names at full weight.
- **S2b (variant), + gated hop: pivots linked to <= 5 chunks, <= 4 names, own forms and names in its descriptions.** Adding names only from rare pivots (records linked to at most 5 chunks) keeps most of the probe gain (38.9% vs 3.3% frozen) and removes S2's real-data cost (MuSiQue-32K +4.2 over v1, +0.6 over S1), but still trails S1 + RM3 on QASPER-64K (-2.0).
- **T2, Real reveal corpus: DetectiveQA clue retrieval (dev gate, 8 novels).** On DetectiveQA, where clues come at 32% of a novel and the answer at 83%, the live memory finds clue chunks no better than frozen records (+0.1); even the oracle bound is +2.2, because what the memory learns late enters as generic words (kill, motive, theft) that the questions use but BM25 weights low.
- **T3 (target 3, variant), S1 + RM3 + gated hop (S2b) in one query (RM3 from the plain S1 ranking).** Target 3: the hop and RM3 were stacked in one query. On test it gives the best MuSiQue-32K so far (83.4, +0.8 over S1 + RM3, +5.0 over v1) and is 0.5 below S1 + RM3 on QASPER-64K [-1.7, +0.4]; on dev it missed the QASPER no-harm margin, so it is not adopted. Memory feedback (records of the top 10 as feedback) and a specificity-gated hop were dropped on dev.
- **T6, S1 + RM3 against CR + RM3 (memory against CR, both with RM3).** With RM3 on both sides, the memory ties Contextual Retrieval on every dataset (MuSiQue-32K +0.3, QASPER-64K +0.0, NovelHopQA -1.3, all intervals across 0); the two miss different questions (the union of hits is +3.9 and +2.9 above the BM25 + RM3 union control), but no tested fusion turns that into a gain.
- **control, Contextual Retrieval + RM3 (8 terms, λ 0.5, no tuning).** CR + RM3 is the control for every RM3 row (target 6): RM3 lifts CR by +2.1 on QASPER-64K test, so the earlier +2.1 of S1 + RM3 over CR was RM3's gain.

## Notes

- S0 p1b ledger: p1b ledger and v1 probe numbers use different states (modified books rebuilt per profile), so their probe cells are not a paired comparison.
