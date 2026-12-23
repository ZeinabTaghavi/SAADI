# V1u report: v1 states re-parsed without the parser's entity cap (new variant, zero calls)

1. **What changed.** S6's second loop found that the published reply parser keeps only the first 5 entities of each reply. Counted on the stored v1 replies (`S6/cap_counts.json`), the cap cut 26% of replies on MuSiQue-32K (18% of entities lost), 21% on QASPER-64K (12%), 32% on NovelHopQA (18%) and 82% on LooGLE (60%). V1u re-parses every stored v1 reply with no cap (same parser, same settings) and rebuilds the memory from the re-parsed rows. No LLM call. Caveat: the prompts of later steps were built from the capped memory; only a rebuild could change that.

2. **Expected movement (before any number, `V1u/primary_V1u.json`, sha in the same folder).** Small gains where the cap cut most (LooGLE, MuSiQue-32K), and a possible rise in live minus frozen, since more late entities reach the records.

3. **Setup.** Validation first: with the cap set back to 5 the re-parse reproduces the stored v1 state on 16 of 16 documents (4 per dataset: record names, aliases, descriptions and links identical). Then S1 live, S1 frozen, S2b and S1 + RM3 with their fixed settings, on V1u and on the v1 state, by the same code (`S6/scripts/s6_score.score`). Keep rule (as S1's): on dev, above v1 on at least two datasets and not more than 0.5 below on any. Variants tried on dev for this idea: 1.

4. **Result (HR@10; V1u minus the v1 state, same scoring).**

   | | MuSiQue-32K | QASPER-64K | NovelHopQA | LooGLE |
   |---|---|---|---|---|
   | Links (all documents) | 63,719 → 77,343 | 65,050 → 73,782 | 29,237 → 35,297 | 15,739 → 39,471 |
   | Dev S1 live | +0.7 [-0.7, +2.1] | +0.5 [+0.0, +1.2] | +0.2 [+0.0, +0.7] | -0.2 [-0.5, +0.0] |
   | Dev keep rule | **passed** (3 of 4 above, minimum -0.16) | | | |
   | **Test S1 live** | 82.6, +0.6 [+0.0, +1.5] | 27.3, -0.6 [-1.4, +0.0] | 21.2, +0.0 [-0.6, +0.6] | 96.9, +0.1 [-0.3, +0.5] |
   | Test S1 frozen | +0.6 | -0.3 | -0.4 | +0.0 |
   | Test S2b | +0.2 | **-0.4 [-0.9, -0.1]** | -0.7 | +0.0 |
   | Test S1 + RM3 | +0.3 | -0.4 | -0.2 | +0.1 |
   | Test live minus frozen: V1u / v1 | -0.5 / -0.5 | -0.1 / +0.2 | -0.2 / -0.7 | +0.1 / +0.0 |

5. **Reading.** A null result. Up to 2.5 times the links (LooGLE) and 13-21% more links elsewhere move test HR@10 by less than 1 point either way, and live minus frozen stays at about 0. The cap explains part of S6's loss (where it cut 93% of replies), but it is not why the memory's state is invisible on real data. The dev pass was a pass inside the noise; test does not confirm it.

6. **Decision.** Kept by the dev rule, but with no test gain it is **not adopted** as a default: the published v1 states stay the base of every row. The cap is reported as a property of the published profile.

7. **Cost.** 0 LLM calls; re-parse and extraction about 10 minutes on CPU.

8. **Files and command.** `bash experiments/v2_steps/V1u/run_all.sh`, then `v1u_score.py --part test` (prints once; it refuses without the dev pass). Results: `results/v2_steps/V1u/` (primary_V1u.json, validate_*.json, extract_*.json, scores_{dev,test}.json). States: `/mnt/cache/taghavi/saadi_v2/states/v1u_*` (MANIFEST.md).
