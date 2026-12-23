# S6 report: read 500-token windows, retrieve 100-token chunks (target 5)

1. **What changed.** The extractor reads 500-token windows, one call per window, instead of one call per 100-token chunk. Records found in a window are mapped back to the 100-token retrieval chunks by character offsets. Retrieval, scoring (S1 / S2b, `primary.json`) and chunks are unchanged.

2. **Expected movement (plan, written before the run).**
   - Calls at most 25% and input tokens at most 40% of tied 100, with no visible HR@10 drop.
   - Keep if the drop is below 3 points.
   - Free check (`primary_S6.json`, sha b14a6a6a): on 2+2 dev documents, windows located (misses at most 2%) and S1 at most 5 points below tied 100.

3. **Setup.**
   - Profile `s6_w500`: the published profile with one change, the output budget raised from 2,048 to 8,192 tokens. With 2,048, 3 of the first 6 window replies were cut off.
   - Decoding: greedy, seed 42. The v1 states were built at temperature 0.6.
   - States: `s6_musique_32k`, `s6_qasper_64k` (test documents: 31 and 16) and the check documents (2+2 dev documents).
   - Rebuild 2 of 4. The test was printed once, after `primary_S6.json`.

4. **Result.** Test, HR@10, the same scoring on the S6 state against the v1 state of the same documents (tied 100):

   | Scoring | MuSiQue-32K S6 | v1 | Difference | QASPER-64K S6 | v1 | Difference |
   |---|---|---|---|---|---|---|
   | S1 live | 77.0 | 82.0 | **-5.0 [-8.5, -1.4]** | 24.8 | 27.9 | **-3.1 [-5.3, -1.2]** |
   | S1 frozen | 76.7 | 82.4 | **-5.8 [-9.3, -2.3]** | 25.2 | 27.7 | **-2.5 [-4.3, -0.8]** |
   | S2b | 77.8 | 82.6 | **-4.8 [-8.5, -1.1]** | 24.9 | 27.6 | **-2.7 [-4.9, -0.6]** |
   | S1 + RM3 | 77.5 | 82.6 | **-5.2 [-8.5, -1.6]** | 26.0 | 29.6 | **-3.6 [-5.4, -2.2]** |

   - **Controls (same runs):**
     - S6 S1 minus BM25: +1.6 [-0.8, +3.9] (MuSiQue-32K), **+2.0 [+0.4, +3.4]** (QASPER-64K).
     - S6 S1 minus CR: **-4.7** and **-2.7**.
   - **Live minus frozen on S6:** +0.3 [+0.0, +0.8] (MuSiQue-32K), -0.4 [-1.0, +0.1] (QASPER-64K).
   - **Pre-registered non-inferiority** (S6 + RM3 against CR + RM3, margins 3.71 and 1.86, `T6/primary_T6_noninf.json`):
     - MuSiQue-32K -4.8 (one-sided lower bound -7.4);
     - QASPER-64K -3.7 (-4.9);
     - Holm p 1.0 on both. **Not non-inferior.**
   - **Cost** (measured token ledger, `S6/cost_test.json`):

     | Dataset | S6 calls | v1 calls | CR calls | S6 input (M tokens) | v1 input | CR input (mostly cached) | Relative cost to CR, S6 / v1 (cached input at 0.1x, output at 4x) |
     |---|---|---|---|---|---|---|---|
     | MuSiQue-32K | 2,600 | 14,624 | 11,747 | 10.4 | 51.4 | 574 | 0.46 / 1.28 |
     | QASPER-64K | 2,692 | 14,835 | 11,893 | 10.2 | 49.6 | 1,097 | 0.21 / 0.68 |

   - **Break-even:** S6 costs the same as CR at a document length of about 20K tokens (MuSiQue-32K) or 15K tokens (QASPER-64K) when cached input is priced at 0.1x. At 0.25x the break-even falls to about 8K and 6K. Above these lengths S6 is cheaper; the full curve is in `cost_test.json`.

5. **Reading.**
   - **Cost target met:** S6 makes 18% of v1's calls with 20% of its input tokens.
   - **Retrieval lost:** HR@10 falls by 3-5 points and the window state is clearly below CR.
   - **Cause, from the saved states:** reading 500 tokens at a time, the model names about 4 new entities per window, where five 100-token calls name about 13.
     - The S6 state has 3.5 times fewer records (MuSiQue-32K 8,770 against 30,796).
     - It has half the links per chunk (1.8 against 3.7).
     - 16% of the gold chunks link to no record at all (v1: 0.5%).
   - **Cause found in the second loop (verified):** the published reply parser keeps only the first 5 entities of each reply (`core/validation.coerce_entity_records`, `max_entities` 5). On MuSiQue-32K test, 1,982 of 2,128 window replies hit this cap: the model wrote 19,575 entity names and 10,428 were kept. An earlier version of this report said no cap was involved; that was wrong. The model also names fewer entities per token in a window (about 9 per 500 tokens against about 13), so part of the loss remains.
   - **Live minus frozen** stays near zero, as with v1.

6. **Decision.** S6 is **dropped** by the plan's keep rule: a drop of at least 3 points on both datasets, and not non-inferior to CR + RM3. The cost model and the measured break-even curve stay as results.

7. **Cost of the step.**
   - Builds: 4 check documents, 1.5 h; 47 test documents, 6.7 h, on 4 GPUs.
   - LLM calls: 5,292 on test, 506 on the check documents.
   - Output tokens: 9.7M on test, with a median reply of about 1,900 tokens. Output dominates S6's cost.

8. **Files and command.**
   - Command: `bash experiments/v2_steps/S6/run_all.sh` (check build, mapping, gate, test build, mapping).
   - Scoring: `python experiments/v2_steps/S6/scripts/s6_score.py --part check|test`.
   - Cost model: `s6_cost.py --part check|test`.
   - Non-inferiority: `python experiments/v2_steps/T6/scripts/t6_noninf.py --evaluate S6 s6_s1_rm3`.
   - Results: `results/v2_steps/S6/`. States and token ledgers: `/mnt/cache/taghavi/saadi_v2/s6/` (MANIFEST).

**Learned.** A single 500-token call is cheap but names about a third as many entities per token. The memory's retrieval value comes from dense record links, so the window idea only works if the call is asked to keep link coverage, for example by listing names as free stubs (the plan's "stubs are free"). Field scoring cannot recover chunks that link to no record.

## Second loop: re-parse without the entity cap (S6u, no LLM call)

- **Loop:** one idea agent and one fresh judge round. The idea agent found the parser cap in the saved replies; I verified it before use. One round only: the best idea was a verified bug with zero cost, and it was built at once.

  | Idea | Judge score | Decision | Result |
  |---|---|---|---|
  | Re-parse the stored replies without the cap | 8 | built (S6u, `primary_S6u.json`, sha d6c808b7, written before any number) | see below |
  | String links: link each chunk to every record whose name or alias appears in it (frozen: forms known at the chunk's step) | 7 | run on dev as a general variant on the v1 states (it applies to any state; rule in `S1/primary_S1s.json`) | not kept: dev +0.7 (MuSiQue-32K), -1.7 (QASPER-64K), +0.2 (NovelHopQA), +0.0 (LooGLE); no test print |
  | Rebuild with a prompt that states the limits | 6 | not built (no gain shown that would need a clean confirmation) | - |
  | Better fallback mapping | 4 | dropped | - |
  | Extra 100-token calls for chunks with no record | 4 | dropped | - |

- **Validation:** with the cap set back to 5, the re-parse reproduces the stored S6 state on all 4 check documents (records and links identical).
- **Check documents (dev):** S1 live 75.0 against S6's 72.5 (MuSiQue-32K, 40 questions) and 25.6 against 25.6 (QASPER-64K). The pre-registered rule (S6u >= S6) was met, so the test was printed once.
- **Test (S6u against the v1 state; S6 in brackets):**

  | Scoring | MuSiQue-32K | QASPER-64K |
  |---|---|---|
  | S1 live | 78.3, **-3.7 [-7.0, -0.2]** (S6 -5.0) | 25.5, **-2.4 [-4.5, -0.3]** (S6 -3.1) |
  | S1 frozen | 77.8, **-4.7** | 25.2, **-2.5** |
  | S2b | 80.4, -2.3 [-5.7, +1.1] | 25.5, -2.0 [-4.1, +0.0] |
  | S1 + RM3 | 78.9, **-3.7** | 25.8, **-3.9** |

  - Chunk links rise from 21,092 to 33,597 (MuSiQue-32K; v1 43,743) and from 21,951 to 29,661 (QASPER-64K; v1 45,070). Cost is unchanged.
- **Decision:** still dropped by the keep rule on MuSiQue-32K (S1 -3.7 >= 3). QASPER-64K passes (-2.4). Removing the cap recovers a quarter to a third of the loss at zero calls. The rest comes from the model naming fewer entities per token in a window, and from prompts that were built from the capped memory.
- **Wider consequence:** the same cap applies to every published state built with 500-token chunks (NovelHopQA, LooGLE, and the DetectiveQA dev build of target 2). It is part of the published v1 profile, which is not edited; it is reported here as a finding.
