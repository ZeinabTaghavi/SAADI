# SAADI v2: run report

Updated 23 Dec 2026, 23:54 (server time). Plan: the Google Doc "SAADI V2". This file replaces the plan document's "Progress log" and "Results table" sections during the run; it is rebuilt from the step files after every step.

Contents: [Summary](#summary) · [Progress log](#progress-log) · [Results table](#results-table) · [Step reports](#step-reports)

## Summary

**Question of the run.** Can the method update make SAADI's entity memory pay off on real data, and in particular can the memory's *state* (records that improve as the book is read) be shown on real text, which was the main reason for the rejection?

**Answer in one paragraph.**
- **Scoring helps, and it is the only real-data gain.** Scoring each word against the chunk and its linked records (S1) gives +3.5 HR@10 on MuSiQue-32K test over v1. With RM3 it reaches 82.6 / 29.6 / 21.2 (MuSiQue-32K / QASPER-64K / NovelHopQA).
- **No v2 setting beats Contextual Retrieval once both use RM3.** S1 + RM3 minus CR + RM3 is +0.3 / +0.0 / -1.3, all intervals across zero. Within margins fixed on dev it is non-inferior to CR + RM3, but that result is exploratory.
- **The memory's state does not show on real data.** Live minus frozen records is about 0 on every benchmark. An oracle bound shows it cannot be larger than about +1 there. On DetectiveQA, a real corpus built around late reveals, the gain is +0.1 with an oracle of +2.2. The stateful mechanism is real only where the query uses a name the text gives the passage later: on the bridge probe the hop reaches 42%, against 3% with frozen records.
- **At the reader, the memory ranking helps when chunks are shown as ranked.** Given the same 3,000 tokens on MuSiQue-32K, S2b gives the reader +2.25 F1 over CR (Holm p 0.006, pre-registered). With neighbouring chunks added, the gap shrinks to +0.85 and is not significant.
- **The reviewers' conclusion holds, now measured.** We say it plainly: the memory matches CR on real benchmarks, and its distinctive advantage is shown only on controlled data.

**What each step showed.**
- **S0.** v1 reproduces the paper (96.5 / 77.7 / 26.1 / 22.0); dev and test splits fixed.
- **S1.** Field scoring: +3.5 on MuSiQue-32K test, about 0 elsewhere; probe 3.3% → 24.4%. It misses its dev keep rule on NovelHopQA by 3 queries.
- **S2 / S2b.** One hop through the memory: probe 42.2% (S2) and 38.9% (S2b, gated). On real data the hop costs about 1 point (S2) or nothing (S2b).
- **S3.** Alias swap: field scoring protects against renamed questions, but frozen records protect as much as live ones, because the model knows the aliases of famous books.
- **S4.** Decision: yellow (probe yes, real data no). Continued with S2b as the default hop.
- **Target 2 (stateful gap).** Oracle bound of at most +1.2 on the benchmarks. DetectiveQA dev gate failed (oracle +2.2 < +3.0), so its test build was not spent. Late information reaches the records as generic words ("kill", "motive"), not names.
- **Target 3 (QASPER).** RM3 beats the hop because QASPER questions name no entity. The memory's own words are worse feedback than the paper's text. Stack S1 + RM3 + S2b: MuSiQue-32K 83.4 (best number of the run), not adopted (QASPER dev -1.0).
- **Target 6 (tie with CR).** The earlier QASPER "+2.1 over CR" was RM3's gain. No setting is ahead of CR + RM3. The memory and CR miss different questions (hit union +3.9 / +2.9 over the control union), but no tested fusion uses that.
- **S5 (identity check).** Both offline gates failed:
  - probe recall 24-26% against 70%, partly a passage bug (fixed: 42 of 50 pairs now carry their evidence);
  - real-pair precision about 0.73 (provisional labels).
  - S5's rebuild was not spent. An offline merge test on the NovelHopQA dev books shows that merges do not help retrieval on real novels: SAME merges (provisional labels) -0.7, no better than a matched DIFFERENT placebo (identity value -0.4 [-1.5, +0.4]). The merges join main-character hub records whose names the questions already use.
- **S6 (500-token windows).** Cheap but worse: 18% of v1's calls and 20% of its input, about half of CR's cost at cached prices (break-even at 15-20K-token documents). But HR@10 falls by 5.0 / 3.1 against the v1 state, and S6 + RM3 is not non-inferior to CR + RM3 (pre-registered test).
  - **Parser cap (found in the second loop):** the published parser keeps only the first 5 entities per reply, and it cut 1,982 of 2,128 window replies. Re-parsing the stored replies without the cap (zero calls) recovers +1.3 / +0.7; S6u is still -3.7 / -2.4, so S6 stays dropped. The same cap is in every published 500-token state (NovelHopQA, LooGLE).
  - At the reader, S6 is non-inferior to CR (+2.06 F1, lower bound +0.89, pre-registered).
- **String links (S6 loop idea, on the v1 states).** Linking each chunk to every record named in it: dev +0.7 / -1.7 / +0.2 / +0.0; not kept.
- **V1u (v1 states without the parser cap).** Test null: +0.6 / -0.6 / +0.0 / +0.1 HR@10; live minus frozen still about 0. The cap is not why the state is invisible on real data.
- **S7 (what the reader receives, MuSiQue-32K, F1).** C2 (plain) +2.25 [+0.81, +3.76] over CR, confirmed; C1 (with neighbours) +0.85, C3 (vs CR + RM3) +0.47, C4 (vs S1) -0.61, none significant. The memory note: dev +3.2, test +2.0 [+0.3, +3.9], no answer leakage; but on test it is not separated from a placebo note (+1.2) or a question-matched CR note (+1.6). The largest reader loss is distraction: gold chunks padded to 3,000 tokens lose 12-14 F1. A second loop found no context-only fix: pruning sentences by memory names loses answers and keeps the distractors, and an evidence classifier shows the memory adds signal over string features (+0.043 AUC on dev) that S2b's ranking already uses.

**Rebuilds used:** 2 of 4 (DetectiveQA dev gate; S6 test build). S5's rebuild and S6's limits-stating prompt rebuild were not spent.

**Best rows.** Retrieval: S1 + RM3 + S2b on MuSiQue-32K test, 83.4 HR@10 (not adopted: QASPER dev -1.0); adopted: S1 + RM3, 82.6 / 29.6 / 21.2. Reader: S2b note, 27.2 F1 on MuSiQue-32K test (CR nb 24.3).

**Next with another day.** The parser cap also cut v1's own replies: 26% / 21% of replies on MuSiQue-32K / QASPER-64K (18% / 12% of entities lost), 32% on NovelHopQA and 82% on LooGLE (60% of entities lost). Re-parsing the stored v1 replies without the cap (V1u, zero calls) passed its dev rule inside the noise and was null on test (+0.6 / -0.6 / +0.0 / +0.1; live minus frozen still about 0). A clean rebuild with no cap would also fix the prompts, but V1u gives no reason to expect a large change; we would spend the day on the reader's distraction loss instead. At the reader, the distraction loss (12-14 F1) is larger than any retrieval gap, and the S7 second loop showed that name- and link-based filters do not reduce it; the next step would need a judgement about facts at query time (an LLM call), which the plan's rules exclude, so it belongs to a different method.

## Progress log

| Date and time | Step | Status | What was done and what was found | Next |
|---|---|---|---|---|
| 18 Dec 2026 | Plan | Written | The plan and the agent prompt were written. No experiment has run yet. | Input check, then S0. |
| 18 Dec 2026, 22:30 | Inputs + S0 | Done | All inputs found (v1 states x4, probe states run 0 and 1b, 3,184 of 3,184 run 1b raw replies, CR contexts x4, E2b list). Study venv was gone: rebuilt in /mnt/cache/taghavi/saadi_v2/venv. S0: v1 reproduces the paper hit for hit on all 4 datasets; test split v1 HR@10 M 78.4, Q 27.4, N 21.2; live minus frozen 0 everywhere; probe cells 1-3: v1 3.3%, p1b 5.6%. | S1: per-word field scoring (BM25F), dev grid, primary.json before any test number. |
| 18 Dec 2026, 22:45 | Reporting | Changed | The Google Doc cannot be written from the server (no signed-in account). By Zeinab's decision, results/v2_steps/REPORT.md on GitHub replaces the doc's "Progress log" and "Results table" from now on; it is rebuilt after every step. Open points sent to Zeinab: LooGLE state is 500-token (plan says 100); NovelHopQA has queries for 16 of 18 books (dev 7, test 9); GPUs now 0-3 only, so S5 and S6 run one after the other. | S1. |
| 18 Dec 2026, 22:55 | S1 | Done, waiting for a decision | BM25F field scoring. The plan's first design fails on dev (saved v1 records are uncapped, up to 298 descriptions); with best-description items and text idf (dev-chosen): test M 82.0 (+3.5), Q 27.9 (+0.5), N 21.2 (+0.0), LooGLE -0.5; tied with CR as a field; live minus frozen about 0. Probe (p1b): 24.4% live vs 3.3% frozen (p < 0.001). Dev keep rule: DROP (NovelHopQA -0.67, limit -0.5). | Zeinab: S2 on top of v1 (rule) or of S1 (plan's S4 setting)? |
| 18 Dec 2026, 23:05 | Decision | Taken | Zeinab: S2 on S1 scoring; S1 stays "dropped by the dev rule (-0.67 vs -0.5, 3 queries)". Because both bases are cheap, S2 runs on both v1 fusion and S1 (2x2). Working mode from now on: decide routine choices, log them here, stop only for rebuilds, a second look at test, deletions and S4. | NovelHopQA dev flips between v1 and S1, then S1b fixes on dev, then S2. |
| 18 Dec 2026, 23:10 | S1b | Done | NovelHopQA gap = churn at the cutoff (9 lost at v1 ranks 7-10, 6 gained, 6 books; no shared trait); 342 of 451 dev queries missed by both (4.9 gold chunks each, strict rule). 5 query-time variants on dev (complementary credit, link strength, query-adaptive weight, entity-first, wide grid): none passes the keep rule; NovelHopQA stays -0.67 (same 3 queries); test changes within ±0.8 except entity-first (N -3.5). Decision: no S1b; S1 stays base for S2. | S2: one hop at query time, on v1 and on S1 (2x2), with the BM25 + RM3 control. |
| 18 Dec 2026, 23:25 | S2 | Done | One hop at query time, 2x2. Probe (p1b): S1 + hop 42.2% vs S1 24.4% vs frozen hop 3.3%; 26 of 39 wrong-direction joins recovered (plan: 15-25); cell 4 frozen 40% (reveal before, as designed), cell 5 0. Real data: hop neutral on S1 (+0.0/+0.3/-0.7), harmful on v1 (Q -5.4, N -4.2); S1 + RM3 beats S1 + hop on QASPER (+1.4). Keep by the plan's rule (vs RM3 on text, +8.6 dev); decision: S4 primary = S1 + hop. | S3 alias table (LLM on GPUs 0-3), then S4. |
| 19 Dec 2026, 00:20 | S1b (learned fusion) | Done | Logistic regression over per-field scores, 5-fold dev CV grouped by document: out-of-fold dev mean 55.4 vs S1 56.4 (QASPER -3); nearly all weight on the S1 score. Dropped by the keep rule; test row reported (Q -1.6 vs S1). Decision: grids stay; a pointwise loss does not fit the strict group rule. | S3 alias mining (running on GPUs 0-3). |
| 19 Dec 2026, 00:20 | S3 (decisions) | Running | Alias model: Qwen3.5-27B (not the indexing model; downloaded to the cache, 52 GB), 40k-token windows, thinking on, seed 42; flashinfer sampler off (no CUDA toolkit on the server). Pairs need a link quote containing both forms; ambiguous forms removed. p1b rows use gold mapped to the probe build by 8-word shingles. | Verify quotes, build swapped queries, score. |
| 19 Dec 2026, 00:35 | S2b (gated hop) | Done | Problem/idea/test from S2's real-data noise: names only from pivots linked to <= 5 chunks, <= 4 names. Dev keep (mean 57.0 vs S1 56.4, S2 55.6), hashed before test. Test vs S1: +0.6 / -0.3 / +0.2 / +0.2 (LooGLE); vs v1 MuSiQue +4.2 [+1.4, +6.7]; probe 38.9% vs frozen 3.3%; QASPER live-frozen +0.6 [+0.1, +1.2]. Still -2.0 vs S1 + RM3 on QASPER. Decision: S2b is a kept variant; S4 is computed for the plan's primary (S2) and reported for S2b too. | S3 scoring when mining ends. |
| 19 Dec 2026, 00:40 | End of day 1 | Summary | **Three most promising findings.** (1) Scoring each record field per word (S1) is what lets the memory reach the top 10: probe 24.4% live vs 3.3% frozen, and MuSiQue-32K +3.5 over v1 on test with the interval above zero. (2) A hop through the records, gated to rare pivots (S2b), lifts the probe to 38.9% (frozen 3.3%) and is +4.2 over v1 on MuSiQue-32K test without the cost the ungated hop has on real data. (3) On real data the stateful part stays near zero under every scoring tried (live minus frozen within ±1.2; only QASPER-64K +0.6 under S2b clears zero), so the real-text evidence must come from the alias-swap test (S3). **Next idea with one more day:** query-time name resolution: when a query names a record by one of its aliases, add the record's other forms at full weight, but only for the matched record and only forms the chunk text could contain (no description words), so an alias in the question finds chunks that use the main name; it is the narrowest form of the hop and is tested directly by the alias-swap items. | S3 alias-swap scoring, then the S4 decision report. |
| 21 Dec 2026, 16:00 | S3 (mining) | Running | Pass 1 (thinking on) finished 19 Dec 01:11, but 34 of 60 windows looped in their reasoning and returned no list; 19 gave lists, 44 pairs pass every quote check. The session ended after pass 1 (nothing ran 19-21 Dec). Decision: pass 2 on all 60 windows in non-thinking mode with presence penalty 1.5; the alias table is the union of both passes, every pair still checked by code. New: results/v2_steps/ZEINABS_INSTRUCTIONS.md, read and answered hourly. | Verify, build swapped questions, score; S4 report. |
| 21 Dec 2026, 16:40 | S3 | Done | 66 code-checked alias pairs (of 397 proposed), 286 swap items on 200 real questions. Swap costs BM25 1.4 (saved state) to 3.5 points (probe build); S1/S2 lose 0-1.4 on the probe build (S2 drop - BM25 drop -3.5 [-6.0, -1.0]) but frozen records protect as well. Live - frozen on swapped questions: +3.8 (S2) where the link comes after the gold, -5.3 where it comes before; not significant (McNemar 0.06 / 0.03, about 30 hits per group). 50-row hand check waiting for Zeinab. | S4 decision report, then stop for Zeinab. |
| 21 Dec 2026, 16:55 | S4 | Done, waiting | YELLOW. Green fails (bridge list live - frozen: M -2.3, Q +0.6, N +0.0 under S2; S2b -1.2 / +1.2 / +0.4). Yellow passes all four checks (probe 42.2% live, +38.9 over frozen and over BM25 + RM3, cell 5: 0). Alias-swap: +3.8 live - frozen where the link comes late, not significant. Report: results/v2_steps/S4_REPORT.md. | Wait for Zeinab: continue on yellow? S2 or S2b as primary? Meanwhile prepare S5's offline check and the 70-pair labelling sheet (no rebuild). |
| 21 Dec 2026, 17:30 | S5 (prep, no build) | Running | Pending identity pairs from run 1b's logs: 3,783 (1,110 rejected SAME AS, 2,268 NEW records naming a shown record, 405 model aliases sharing no token), about 1.2 per chunk; 64 probe SAME pairs for the recall gate. Diagnostics: at the far reveal the record was in the prompt for 17 of 30 but only 3 joined (8 never, 6 wrong way); 9 of 12 joins without a gold link are title duplicates (Doctor Sinchipuma / Sinchipuma). Indexing model downloading (not on this server). | Offline check on GPUs 0-3, then the labelling sheet for Zeinab. |
| 21 Dec 2026, 16:34 | Working mode | Started | Zeinab's new mode: no stops, improvement loop per target, 4 rebuilds allowed. Decision: run S3 part 3 even though 286 items exist, because the existing swaps barely matter for retrieval (BM25 drop 1.4); LLM-written questions from a gold sentence with form A make the name matter. Provisional alias labels from Qwen3.5-27B (not the indexing model). GPU jobs moved to a nohup queue. | Score part 3; target-2 loop. |
| 21 Dec 2026, 16:44 | Target 2, loop 1 | Running | Oracle on dev: later information in the records can add at most +0.0 / +1.2 / +0.9 HR@10 (MuSiQue / QASPER / NovelHopQA) against +21.1 on the probe; the null is a property of the benchmarks. Three idea/judge rounds: build a DetectiveQA dev gate (real novels, clues at 32% of the book, reveal at 83%); split and gate fixed before the build. Decision: the gate build is counted as rebuild 1 of 4 (honest count). | DetectiveQA dev build queued after S3 part 3 and the S5 check. |
| 21 Dec 2026, 16:49 | Target 1 (S3 part 3 + S4) | Done | 162 LLM-written alias-swap items from 52 pairs (provisional pair labels from Qwen3.5-27B: 49 YES, 17 NO). Where the name matters the swap costs BM25 24.7 points, S1 18.5, S2b 17.3, v1 30.9; frozen records protect as much as live (live-frozen within ±1.3). S4 stays yellow; S2b is the default hop. | Target 2 DetectiveQA gate (queued), target 3 loop round 2. |
| 21 Dec 2026, 16:58 | Target 3 | Done (loop 1) | RM3 beats the hop on QASPER because the questions name no entity: the hop pivots on generic records, and memory feedback is worse than RM3 (-1.7 dev, dropped by its pre-check). G-hop lost MuSiQue (-1.8). The stack S1 + RM3 + S2b was not adopted on dev (QASPER -1.0), but its one test print is the best MuSiQue-32K so far (83.4, +5.0 over v1) and -0.5 vs RM3 on QASPER. | S5 check v2 + provisional labels queued after the DetectiveQA build. |
| 21 Dec 2026, 17:06 | S5 check, S6 code | Running | S5 check v1 fails its gate: probe recall 24% (12/50) after fixing my gold labels (family D links a person to their boat, so those pairs are not identities). Check v2 (passage shown, one pair per call) written before any v2 number and queued with provisional labels (Qwen3.5-27B). S6 code: 500-token windows built by the unchanged runner, records mapped to the v1 100-token chunks by character offsets; free check on 2+2 dev documents gates the test build. | Queue: DetectiveQA build, S5 check v2, S6. |
| 21 Dec 2026, 17:20 | Target 6 (tie with CR), loop 1 | Done | Plain answer: no v2 setting is ahead of CR. The QASPER +2.1 was RM3's (CR + RM3 control added; S1 + RM3 minus CR + RM3 on test: +0.3 / +0.0 / -1.3). Memory and CR miss different questions (union +3.9/+2.9 over the control union), but RRF does not use it. Non-inferiority margins fixed on dev and hashed (MuSiQue 3.71, QASPER 1.86); S1 + RM3 passes them (exploratory). DetectiveQA novels all fit CR's window, so the long-book regime does not occur there. | DetectiveQA gate when its build ends; S5 check v2; S6 (confirmatory non-inferiority on S6 + RM3). |
| 21 Dec 2026, 17:27 | S6 prep | Ready | Token ledger added to the build backend (opt-in, outputs unchanged) for S6's cost model; S6 settings hashed (primary_S6.json) before any S6 number; DetectiveQA test build prepared (runs only if the dev gate passes). | DetectiveQA dev gate (~19:00), then S5 check v2 and S6. |
| 21 Dec 2026, 18:26 | Target 2 (stateful gap), DetectiveQA gate | Done (negative) | DetectiveQA dev build (8 novels, 93 min): clue recall@10 live - frozen +0.1, oracle - frozen +2.2 [+0.2, +5.0], under the +3.0 gate fixed before the build, so the test build (rebuild) was not run. Late-only record words are generic (kill, motive), not names. Rebuilds used: 1 of 4. | S5 check v2 (running next), then S6. |
| 21 Dec 2026, 18:34 | S5 offline gate, check v2 | Failed (provisional labels) | One pair per call with a passage: probe recall 26% (gate 70%), 5 wrong in the first 40 real YES (gate 4), 0 YES on 30 hard negatives (gate 2). Half the true probe pairs have no evidence in the text at check time, and the check answers NO there instead of UNSURE; on pairs with explicit evidence it says YES 13 of 25. No rebuild spent. | S5 idea/judge loop (CPU) while the S6 builds run. |
| 21 Dec 2026, 19:07 | S5 (target 4) loop | Running | Three idea/judge rounds. Check v3 (causal co-mention passage) puts the evidence in the passage for 42 of 50 probe pairs (v2: 25), but real-pair precision stays near 0.73. Decision, fixed before numbers: no probe rebuild for S5; an offline merge test on the 7 NovelHopQA dev books instead (5,248 candidate pairs by a fixed token rule; arms: none / check-YES / label-SAME / all / placebo). First arm: merging all candidates -0.7 HR@10 (1 up, 4 down). Human audit sheet: results/v2_steps/S5/audit_100.md. | Labels and check on the dev pairs after S6 (queued), then the remaining arms. |
| 21 Dec 2026, 19:27 | S6 check build | Running | MuSiQue-32K check build done (2 dev documents, 139 windows, 43 min; 170 calls against 776 v1 chunks). With the 8192 output budget, 13 of 139 window replies still reach the cap (long copies of the window text, not loops); the published 2048 would cut most of them. QASPER-64K check build running. | S6 gate, then the test build. |
| 21 Dec 2026, 20:15 | S6 free check | Passed | Check on 2+2 dev documents (gate fixed before): windows located 100%; S1 HR@10 at window 500 vs tied 100: MuSiQue-32K -2.5 (40 q), QASPER-64K -4.8 (125 q; limit -5). Cost on these documents: S6 makes 18% of v1's calls with 20% of its input tokens; relative to CR (cached input at 0.1x, output at 4x) S6 costs 0.52 (MuSiQue) and 0.21 (QASPER), v1 1.28 and 0.68. Test build queued (rebuild 2 of 4). | S5 merge test (running), then the S6 test build. |
| 21 Dec 2026, 20:39 | S5 (target 4) | Done (dropped) | Offline merge test on 7 NovelHopQA dev books (5,248 candidate pairs; labels provisional): check-YES merges +0.0, label-SAME merges -0.7 [-1.5, +0.4], placebo -0.2; identity value -0.4. Losses come from merging hub records of main characters (Betsy, Dolly, Marius, Dorothea), which dilutes names the questions already use. S5 probe rebuild not spent. Report: S5_REPORT.md. | S6 test build (running), then S6 scoring and non-inferiority. |
| 21 Dec 2026, 20:53 | End of day (21 Dec) | Summary | **Best row so far:** S1 + RM3 + gated hop (T3 stack) MuSiQue-32K 83.4 / QASPER-64K 29.1 / NovelHopQA 21.4 (test; not adopted, QASPER dev -1.0); the kept rows are S2b (82.6 / 27.6 / 21.4) and the S1 + RM3 control (82.6 / 29.6 / 21.2). None is ahead of CR + RM3 (82.3 / 29.6 / 22.5). **Three most useful findings.** (1) The memory's state does not reach real data: live - frozen about 0 everywhere, and the oracle bound is small (DetectiveQA dev oracle +2.2, gate failed), because late information enters records as generic words, not names. (2) Identity work does not help real-book retrieval: even merges a stronger model calls correct give -0.7 on NovelHopQA dev, no better than a matched placebo; merges join hub records of main characters. (3) The memory and CR miss different questions (hit union +3.9 / +2.9 over the control union on test), but no rank fusion uses that. **Next:** S6 test build (running, rebuild 2 of 4), then S6 scoring and the pre-registered non-inferiority test; S7 reader packaging (dev contexts built, idea/judge loop running; reader on GPUs after S6). |
| 21 Dec 2026, 21:10 | S7 (target 7) loop | Running | Three idea/judge rounds (35 min). Free coverage sweep on dev: at 3K tokens S2b has all evidence in context for 48.7% of questions with neighbours (CR 41.9%) and 42.3% without (CR 28.7%); the edge comes from S1 field scoring, not the hop. Entity-directed neighbours fail their free gate. Final design pre-registered (primary_S7.json, sha 3585c864): reader F1 for S2b / S1 / CR / CR+RM3 / BM25 at 3K with identical packaging, Holm over 4 contrasts, S6 non-inferiority to CR on test. Decision: no 4th round (best score 7; time box reached). | Dev reader queued after the S6 test build. |
| 23 Dec 2026, 22:13 | Session | Restarted | My session ended on 22 Dec, about 42 hours of idle time; the queued GPU jobs finished on 22 Dec (S6 test build 03:12, S7 dev reader 03:51). | Score S6, continue S7. |
| 23 Dec 2026, 22:13 | S6 (target 5) | Done (dropped) | Test, printed once: S1 on the 500-token-window state is -5.0 (MuSiQue-32K) and -3.1 (QASPER-64K) HR@10 below the v1 state; S6 + RM3 is not non-inferior to CR + RM3 (pre-registered, Holm p 1.0). Cost: 18% of v1's calls, 20% of its input; relative cost to CR 0.46 / 0.21 at cached input 0.1x. Cause: the model names about 4 new entities per window against about 13 in five 100-token calls, so 16% of gold chunks link to no record. | S7 test. |
| 23 Dec 2026, 22:13 | S7 dev | Read | Dev, MuSiQue-32K, reader F1 at 3K tokens: S2b with neighbours 29.1, CR 29.3 (primary -0.2 [-2.8, +2.2]): the memory's coverage edge (48.7% vs 41.9% all evidence in context) does not become F1. The memory note passes the plan's keep rule: +3.2 [+1.8, +4.8] (CR's context as the note: -2.6). Leakage audit: no question has its answer only in a note; the gain sits on questions whose answer is already in a shown chunk. Exploratory controls added after dev (question-matched CR note, random-record memory note) run on dev and test with the test run. | S7 test (running). |
| 23 Dec 2026, 22:30 | S6 second loop | Done | Idea agent found (and I verified) that the published parser keeps only 5 entities per reply: 1,982 of 2,128 S6 window replies were cut, 19,575 names written, 10,428 kept. Re-parsing the stored replies without the cap (S6u, zero calls, pre-registered, validated to reproduce S6 at cap 5): test S1 78.3 / 25.5, i.e. -3.7 / -2.4 against v1 (S6: -5.0 / -3.1). Still dropped on MuSiQue-32K. The cap also applies to the published 500-token states (NovelHopQA, LooGLE, DetectiveQA). | S7 test (running); string links on the v1 dev states. |
| 23 Dec 2026, 22:31 | S1 + string links (dev) | Not kept | Linking each chunk to every record whose name or alias it contains (no LLM; rule pre-registered in S1/primary_S1s.json): dev +0.7 MuSiQue-32K, -1.7 QASPER-64K (links more than double), +0.2 NovelHopQA, +0.0 LooGLE. Fails the keep rule; no test print. | S7 test. |
| 23 Dec 2026, 23:38 | S7 | Done | Test printed once (MuSiQue-32K, 621 questions, reader F1, pre-registered): C2 plain S2b - CR **+2.25 [+0.81, +3.76], Holm p 0.006**; C1 with neighbours +0.85 (n.s.); C3 vs CR + RM3 +0.47; C4 vs S1 -0.61. S6 non-inferior to CR at the reader (+2.06, lower bound +0.89). Memory note: test +2.0 [+0.3, +3.9] (dev +3.2, kept), no leakage, but not separated from a placebo note (+1.2) or a question-matched CR note (+1.6). Gold padded to 3K loses 12-14 F1. | V1u: v1 states re-parsed without the cap (dev). |
| 23 Dec 2026, 23:38 | Parser cap in v1 | Measured | The 5-entity cap also cut v1's replies: MuSiQue-32K 26% of replies (18% of entities), QASPER-64K 21% (12%), NovelHopQA 32% (18%), LooGLE 82% (60%). Counts in S6/cap_counts.json. Decision: re-parse the stored v1 replies without the cap (zero calls) and score S1 on dev first (V1u), because it is free and could move every row. | V1u dev. |
| 23 Dec 2026, 23:43 | V1u (new variant, zero calls) | Done, not adopted | v1 states re-parsed without the 5-entity cap (validated: cap 5 reproduces 16 of 16 documents exactly). Dev keep rule passed inside the noise (+0.7 / +0.5 / +0.2 / -0.2); test printed once: +0.6 / -0.6 / +0.0 / +0.1 HR@10, live minus frozen still about 0. The cap is not why the state is invisible on real data. V1u_REPORT.md. | S7 second loop (reader distraction). |
| 23 Dec 2026, 23:43 | End of day (23 Dec) | Summary | **Best rows:** retrieval S1 + RM3 + S2b, MuSiQue-32K 83.4 HR@10 test (not adopted); adopted S1 + RM3 82.6 / 29.6 / 21.2. Reader: S2b note 27.2 F1 on MuSiQue-32K test (CR nb 24.3). **Three most useful findings.** (1) At the reader, the memory ranking beats CR when chunks are shown as ranked: +2.25 F1, Holm p 0.006, pre-registered (S7 C2); with neighbours the gap is +0.85, n.s. (2) The published parser keeps only 5 entities per reply; it cut 93% of S6's window replies and 21-82% of v1's, but removing it (zero calls) changes v1's real-data numbers by under 1 point and live minus frozen stays about 0. (3) The reader's largest loss is distraction, not retrieval: gold chunks padded to 3,000 tokens lose 12-14 F1, and gold's own neighbours cost 6. **Next:** an S7 second loop on reader-side distraction (dev only first). |
| 23 Dec 2026, 23:54 | S7 second loop | Closed (negative) | 3 idea/judge rounds (scores 7, then 5/4, then 5). Sentence pruning with memory names failed its free gate on dev (answer kept 77.8% vs 86.0%, non-gold share not lowered). Offline evidence classifier: memory features add +0.043 [+0.032, +0.054] AUC over string features, but S2b's rank already matches the classifier and keeps more full chains at 1.5K (21.9% vs 17.2%); gate failed. No reader call spent. Decision: close S7. | Final summary. |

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
| S0 | v1, published |  | 78.4 | 27.4 | 21.2 | 19.9 (drop **+2.1 [+0.7, +3.7]**) | 3.3 | M -0.3 [-1.0, +0.3] / Q +0.1 [-0.8, +0.8] / N +0.0 [-0.9, +0.8] | at most 1.25 | reference |
| S1b (variant) | S1 + string links: each chunk also linked to every record whose name or alias appears in its text (frozen: forms known at the chunk's step; forms in > 5% of chunks skipped) | S1 (dev only) | dev +0.7 [-1.1, +2.4] | dev -1.7 [-3.6, +0.0] | dev +0.2 [-1.0, +1.4] |  |  | dev: M +0.4 / Q -1.2 / N -0.2 | 0 (index-time string matching) | not kept (dev: QASPER-64K -1.75 < -0.5); no test print |
| V1u (variant) | v1 states with every stored reply re-parsed without the parser's 5-entity cap (no LLM call); S1 scoring | v1 state, same scoring (S1 live) | 82.6 (+0.6 [+0.0, +1.5]) | 27.3 (-0.6 [-1.4, +0.0]) | 21.2 (+0.0 [-0.6, +0.6]) |  |  | M -0.5 / Q -0.1 / N -0.2 / L +0.1 (v1: -0.5 / +0.2 / -0.7 / +0.0) | 0 | dev keep rule passed inside the noise; test null (LooGLE 96.9, +0.1 [-0.3, +0.5]); not adopted |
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
| S5 | Identity check at index time (pending links + short check); offline merge test on NovelHopQA dev (7 books) | no merge (A0, same code) |  |  |  |  |  | dev merge test (labels provisional): check-YES merges +0.0 [-0.6, +0.6]; label-SAME merges -0.7 [-1.5, +0.4]; identity value (SAME - matched DIFFERENT placebo) -0.4 [-1.5, +0.4] | check: about 0.7 short calls per candidate record (5,248 on 7 dev books) | dropped: both plan gates failed (probe recall 24-26% < 70%); no probe rebuild spent |
| S6 | Extractor reads 500-token windows, retrieval stays at 100-token chunks (records mapped by offsets); S1 scoring | v1 state, same scoring (tied 100) | 77.0 (**-5.0 [-8.5, -1.4]**) | 24.8 (**-3.1 [-5.3, -1.2]**) | not built |  |  | M +0.3 [+0.0, +0.8] / Q -0.4 [-1.0, +0.1] | 0.18 of v1's calls, 0.20 of its input; relative cost to CR 0.46 (M) / 0.21 (Q) at cached input 0.1x | dropped (keep rule: drop < 3; S6 + RM3 not non-inferior to CR + RM3) |
| S6 (variant) | S6 with the stored window replies re-parsed without the parser's 5-entity cap (no LLM call) | v1 state, same scoring (tied 100) | 78.3 (**-3.7 [-7.0, -0.2]**) | 25.5 (**-2.4 [-4.5, -0.3]**) | not built |  |  | M +0.5 [+0.0, +1.1] / Q +0.3 [-0.2, +0.9] | same as S6 | dropped (MuSiQue-32K drop 3.7 >= 3); recovers a quarter to a third of S6's loss |
| S7 | What the reader receives (MuSiQue-32K, reader F1 at 3,000 tokens): S2b ranking vs CR, plain and with neighbours; pre-registered contrasts C1-C4 (Holm) | CR with the same packaging (reader F1, not HR@10) | C1 nb +0.85 [-0.71, +2.41] (Holm p 0.84); **C2 plain +2.25 [+0.81, +3.76] (Holm p 0.006)**; C3 vs CR + RM3 +0.47; C4 vs S1 -0.61 | not run | not run |  |  | - | 0 index-time; 14,904 reader prompts on test | C2 confirmed, C1 not; plain stays the default; S6 non-inferior to CR at the reader (+2.06, lower bound +0.89) |
| S7 (variant) | One-line memory note per context unit (plan), with CR context as its control and two exploratory controls (placebo note, question-matched CR note) | S2b nb without the note (reader F1) | dev **+3.2 [+1.8, +4.8]**; test **+2.0 [+0.3, +3.9]**; vs placebo +1.2 [-0.7, +3.2]; vs question-matched CR note +1.6 [-0.3, +3.7] | not run | not run |  |  | - | 0 (notes from existing records; 206 tokens per context) | kept by the plan's dev rule; on test not separated from a placebo note |
| S7 (second loop) | Reader distraction: sentence pruning with memory names (refilled to 3K; on a neighbour pool) and a chunk-level evidence classifier (memory vs string features); free gates and offline checks only | S2b plain 3K / rank truncation at matched tokens (dev, no reader call) | pruning: answer kept 77.8% vs 86.0% (gate failed); classifier: memory +0.043 [+0.032, +0.054] AUC over strings, full chains at 1.5K 17.2% vs 21.9% for S2b rank (gate failed) | not run | not run |  |  | - | 0 (no reader call spent) | closed: both gates failed before any reader call |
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

### One sentence per step

- **S0, v1, published.** The saved v1 states reproduce the paper's full-set HR@10 hit for hit on all four datasets; on the test split v1 is MuSiQue-32K 78.4, QASPER-64K 27.4, NovelHopQA 21.2, live and frozen records are indistinguishable, and on the probe live HR@10 is 3% (cells 1-3).
- **S1b (variant), S1 + string links: each chunk also linked to every record whose name or alias appears in its text (frozen: forms known at the chunk's step; forms in > 5% of chunks skipped).** Linking chunks to every record named in them (no LLM) adds up to 2.6 times the links; it helps MuSiQue-32K slightly on dev (+0.7) but dilutes QASPER-64K (-1.7), so cross-chunk inheritance by name alone is not a usable memory benefit.
- **V1u (variant), v1 states with every stored reply re-parsed without the parser's 5-entity cap (no LLM call); S1 scoring.** The published parser kept only 5 entities per reply (cutting 21-32% of v1's replies, 82% on LooGLE); re-parsing without the cap adds 13-151% links but moves test HR@10 by under 1 point and leaves live minus frozen at about 0, so the cap is not why the state is invisible on real data.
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
- **S5, Identity check at index time (pending links + short check); offline merge test on NovelHopQA dev (7 books).** A short identity check cannot reach the plan's gate (probe recall 26%, real precision about 0.7), and on real novels even merges a stronger model calls correct do not help retrieval (-0.7 on dev, no better than a matched placebo), because they join main-character hub records whose names the questions already use.
- **S6, Extractor reads 500-token windows, retrieval stays at 100-token chunks (records mapped by offsets); S1 scoring.** Reading 500-token windows cuts calls to 18% and input to 20% of v1 (about half of CR's cost at cached prices), but the model names about a third as many entities per token, so 16% of gold chunks link to no record and HR@10 falls by 5.0 (MuSiQue-32K) and 3.1 (QASPER-64K).
- **S6 (variant), S6 with the stored window replies re-parsed without the parser's 5-entity cap (no LLM call).** The published parser kept only the first 5 entities of each reply, which cut 1,982 of 2,128 window replies; re-parsing the stored replies without the cap (zero calls) recovers +1.3 / +0.7 HR@10 over S6, but the window build stays 3.7 / 2.4 below the 100-token build.
- **S7, What the reader receives (MuSiQue-32K, reader F1 at 3,000 tokens): S2b ranking vs CR, plain and with neighbours; pre-registered contrasts C1-C4 (Holm).** Given the same 3,000 tokens, the memory ranking gives the reader +2.25 F1 over CR when chunks are shown as ranked (all evidence in context for 44.9% vs 33.2% of questions), but adding neighbours closes the gap (+0.85, n.s.); the larger loss is distraction: gold chunks padded to 3,000 tokens lose 12-14 F1.
- **S7 (variant), One-line memory note per context unit (plan), with CR context as its control and two exploratory controls (placebo note, question-matched CR note).** The memory note passes the plan's rule on dev and holds against no note on test, with no answer leakage (1 question, scored 0), but on test it does not beat a random-record note or a question-matched CR note at 95%, so part of its gain is the note format.
- **S7 (second loop), Reader distraction: sentence pruning with memory names (refilled to 3K; on a neighbour pool) and a chunk-level evidence classifier (memory vs string features); free gates and offline checks only.** The memory carries evidence signal that string features do not (+0.043 AUC on dev), but S2b's ranking already uses it, and no name- or link-based filter removes the look-alike passages that cost the reader 12-14 F1.
- **T2, Real reveal corpus: DetectiveQA clue retrieval (dev gate, 8 novels).** On DetectiveQA, where clues come at 32% of a novel and the answer at 83%, the live memory finds clue chunks no better than frozen records (+0.1); even the oracle bound is +2.2, because what the memory learns late enters as generic words (kill, motive, theft) that the questions use but BM25 weights low.
- **T3 (target 3, variant), S1 + RM3 + gated hop (S2b) in one query (RM3 from the plain S1 ranking).** Target 3: the hop and RM3 were stacked in one query. On test it gives the best MuSiQue-32K so far (83.4, +0.8 over S1 + RM3, +5.0 over v1) and is 0.5 below S1 + RM3 on QASPER-64K [-1.7, +0.4]; on dev it missed the QASPER no-harm margin, so it is not adopted. Memory feedback (records of the top 10 as feedback) and a specificity-gated hop were dropped on dev.
- **T6, S1 + RM3 against CR + RM3 (memory against CR, both with RM3).** With RM3 on both sides, the memory ties Contextual Retrieval on every dataset (MuSiQue-32K +0.3, QASPER-64K +0.0, NovelHopQA -1.3, all intervals across 0); the two miss different questions (the union of hits is +3.9 and +2.9 above the BM25 + RM3 union control), but no tested fusion turns that into a gain.
- **control, Contextual Retrieval + RM3 (8 terms, λ 0.5, no tuning).** CR + RM3 is the control for every RM3 row (target 6): RM3 lifts CR by +2.1 on QASPER-64K test, so the earlier +2.1 of S1 + RM3 over CR was RM3's gain.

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
| learned fusion (added later, own hashed file) | 81.3 (**+2.9**; -0.6) | 26.3 (-1.1; **-1.6**) | 21.7 (+0.4; +0.4) | 96.4 (-0.9; -0.4) | 25.6 / 3.3 |

Live minus frozen stays within ±1 point on every variant and dataset except the query-adaptive weight on MuSiQue-32K against frozen with its own dev weights (+2.1); at the same weights it is -0.5. Complementary credit gives exactly +0.0 on all three datasets: its rankings do differ between live and frozen (377 of 621 MuSiQue-32K top 10s), but the hit flips cancel. Entity-first frozen reaches 18.9% on the probe: a record found by the query's name pulls in the gold chunk even with the frozen record, because the probe query names the record that holds form 2.

   **Learned fusion** (problem: S1's best weights sat on the grid edge; idea: fit the field weights with a logistic regression over per-field scores, one model pooled over the four datasets, C chosen by 5-fold cross-validation grouped by document; test: out-of-fold dev HR@10 under the keep rule). Out-of-fold dev: 82.8 / 23.9 / 21.1 / 93.9 (S1: 82.1 / 26.9 / 22.2 / 94.6); the model puts almost all weight on the S1 score (1.19) and a small negative weight on the summary (-0.20). Settings hashed in `results/v2_steps/S1b/primary_learned.json` (commit 5e71ebb) before the test run. A pointwise loss does not fit the strict hit rule (all chunks of a group in the top 10).

5. **Reading.** The NovelHopQA dev gap of S1 is three queries of cutoff churn, and no query-time change moves it; it is inside the noise of a 451-query dev set over 7 books. The variants change the real-data numbers by at most ±0.8 except entity-first, which hurts multi-chunk questions as expected. None changes the probe result, which is carried by the field scoring itself. The query-adaptive weight is the only variant with a positive sign everywhere on test, but too small to matter, and it was not selected by the dev rule.

6. **Decision.** No variant passes the keep rule; none becomes S1b. Each stays in the table as "not kept". S1 stays the base for S2 (Zeinab's decision), marked "dropped by the dev rule (-0.67 vs -0.5, 3 queries)".

7. **Cost.** No LLM call, no GPU. Dev grid: 810 settings x 4 datasets in about 2 minutes; test application about 75 s on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S1b/run_all.sh`. Code: `experiments/v2_steps/S1b/scripts/` (`flips.py`, `s1b.py`, `s1b_report.py`, `learned.py`); engine switches `comp` and `rec_scale` in `common/v2/scorer.py`. Results: `results/v2_steps/S1b/`. Cache: `/mnt/cache/taghavi/saadi_v2/runs/S1b/`.

### S2 report: one hop through the memory at query time

Source: [S2_REPORT.md](S2_REPORT.md)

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

**S2b, a gated hop (added after S2, own switch and hashed file).** Problem: on real data the hop adds 5 to 8 names per query, mostly neighbours of main characters, and on MuSiQue-32K's bridge list live falls below frozen (-2.3). Idea: add names only from pivots whose record links to at most R chunks, at most n names, optionally only the pivot's own forms and names inside its descriptions. Test: dev grid (λ x R x n x kinds, 72 settings); keep if it beats BM25 + RM3 on MuSiQue-32K dev, is never more than 0.5 below S1 on dev, and beats S2 on mean dev. Selected on dev and hashed (`results/v2_steps/S2/primary_S2b.json`, commit 214584a) before test: λ 0.25, R 5, n 4, own forms only; dev mean 57.0 (S1 56.4, S2 55.6), keep. Test (difference from S1): MuSiQue-32K 82.6 (+0.6), QASPER-64K 27.6 (-0.3), NovelHopQA 21.4 (+0.2), LooGLE 97.0 (+0.2); against v1 MuSiQue-32K **+4.2 [+1.4, +6.7]**; against S1 + RM3 QASPER-64K **-2.0**. Live minus frozen: M +0.3, Q **+0.6 [+0.1, +1.2]**, N +0.0; bridge list M -1.2, Q +1.2, N +0.4. Probe (p1b) cells 1-3: 38.9% live, 3.3% frozen (S2 42.2%, difference not significant, p = 0.25); cell 5: 0. Full numbers: `results/v2_steps/S2/numbers_S2b.md`. Reading: the gate removes the hop's real-data cost while keeping most of the probe gain; the real-data stateful part stays at most +0.6.

6. **Decision.** **Keep** by the plan's rule (on MuSiQue-32K dev, S1 + hop beats BM25 + RM3 by +8.6 [+5.7, +11.5]). Reported with its cost: on real data the hop does not beat its own base and loses to S1 + RM3. The hop on v1 is reported as the other cell of the 2x2, not kept. The primary setting for S4 is S1 + hop (plan, S4).

7. **Cost.** No LLM call, no GPU, no rebuild. Dev grid about 90 s, test application about 90 s on 60 cores.

8. **Files and command.** `bash experiments/v2_steps/S2/run_all.sh`. Code: `experiments/v2_steps/common/v2/hop.py` (pivots, added names, availability steps), `experiments/v2_steps/S2/scripts/s2.py`, `s2_report.py`; engine switch `term_mask` in `scorer.py`. Results: `results/v2_steps/S2/` (primary_S2.json, numbers). Cache: `/mnt/cache/taghavi/saadi_v2/runs/S2/` (rankings and the added names of every query).

### S3 report: alias-swap queries, a real-text test of the memory

Source: [S3_REPORT.md](S3_REPORT.md)

1. **What changed.** No change to any method: S3 builds a new test. An LLM that is not the indexing model (Qwen3.5-27B; indexing used Qwen3-30B-A3B-Instruct-2507) lists, per window of about 40k tokens of each of the 10 probe books (original text), characters with two name forms that share no word, with one quote per form and one quote that states the link. Code checks every quote in the book and keeps a pair only if both forms are in their quotes and both are in the link quote. Real NovelHopQA questions on these books that contain one form get the other form instead (code only); an item is kept only if the new form is absent from every gold chunk. Each method is scored on the original and the swapped question with the same gold chunks.

2. **Expected movement (written before the run).** The swap removes the name the question was written with and puts in a form that no gold chunk contains. BM25 and BM25 + RM3 lose most: a drop of 3 to 8 HR@10 points (NovelHopQA's base rate is only about 20%, so drops are bounded). Contextual Retrieval loses about as much as BM25 unless its contexts name the character by both forms. v1 loses slightly less than BM25 (its memory channel matches the alias, but at weight 0.5 and z-scored). S1 loses 2 to 4 points less than BM25, because the alias sits in the name field of every chunk linked to the character's record. S1 + hop (S2) loses least: the hop puts the original name back at weight 0.25. Live minus frozen on the swapped questions: near 0 when the link was stated before the gold chunk, positive (+1 to +3) when it was stated after, if the memory learned it there; the "after" group may be small. Limit to state: the books are famous, so the indexing model may know the aliases from pre-training, and the frozen view then already has them.

   **Decisions taken before the run.** Alias pairs need a link quote that contains both forms (verifiable by code); pairs whose form names two characters in one book are removed. Both swap directions are used. Matches in the question use the full form or the form without its title. The p1b ledger exists only on the probe build (the same books with the persona sentences inserted): its rows use gold chunks mapped by shared 8-word shingles, and are compared with run 0 on the same build. Intervals resample the 9 books, so they will be wide.

3. **Setup.** Alias model Qwen3.5-27B on GPUs 0-3 (tensor parallel 4, seed 42), 60 windows of at most 40k tokens. Pass 1 (thinking on) looped in its reasoning on 34 windows; pass 2 (thinking off, presence penalty 1.5) reran all 60; the table is the union. 1,403,000 output tokens over 120 calls (5,191 s + 1,660 s). No index-time call: S3 builds an evaluation set. Of 397 distinct pairs proposed, **66 pass every code check** (368 link quotes were not found in the book word for word, 124 did not contain both forms, 92 pairs shared a word); 35 match exactly character for character, the rest after case and punctuation folding. **286 items** from 34 pairs and 200 distinct questions (134 candidates dropped because the new form is in a gold chunk). Link position: before the gold 114, after 132, inside 40. Part 3 (LLM-written questions) was not needed. Methods use the hashed settings of S1, S2, S2b and RM3; nothing is tuned on these items. The hand check of 50 rows (`results/v2_steps/S3/alias_check_50.md`) is waiting for Zeinab; some pairs are clearly weak (for example "Catherine / the mistress's", "Mr. Darcy / my nephew"), and five pairs give 116 of the 286 items (Emma / Miss W. 33, Catherine / the mistress's 25, Elizabeth / Eliza 24, Mr. Darcy / my nephew 19, Oliver / Nolly 19).

4. **Result.** HR@10, original → swapped question (drop, books resampled), saved v1 NovelHopQA state, all 286 items: BM25 20.6 → 19.2 (+1.4), BM25 + RM3 21.0 → 19.2 (+1.7), Contextual Retrieval 23.1 → 20.3 (**+2.8**), v1 22.0 → 19.9 (**+2.1**), S1 22.0 → 19.6 (**+2.4**), S1 + hop (S2) 20.6 → 19.9 (+0.7), S1 + gated hop (S2b) = S1 (no NovelHopQA pivot links to 5 chunks or fewer). Live minus frozen on the swapped question (`results/v2_steps/S3/live_minus_frozen_by_group.md`):

| Method (saved state) | link before the gold (114) | link after the gold (132) | all (286) |
|---|---|---|---|
| v1 | -0.9 | +0.0 | -0.3 |
| S1 | -2.6 [-6.9, +0.0] | +2.3 [+0.0, +3.9] (p = 0.25) | +0.0 |
| S1 + hop (S2) | -5.3 [-10.3, +0.0] (p = 0.03) | **+3.8 [+1.0, +9.1]** (p = 0.06) | -0.3 |

On the probe build (same books with the persona sentences; gold mapped by shingles) the swap costs BM25 3.5 points, v1 4.5 (run 0) and 3.8 (p1b), and S1, S2 and S2b only 0 to 1.4: the drop of S2 minus the drop of BM25 is **-3.5 [-6.0, -1.0]** on the p1b build and S2b **-2.8 [-5.7, -0.6]** on the run-0 build. But the frozen records protect as well as the live ones there (live minus frozen on the swapped question within ±1.5 in every group). Full tables: `results/v2_steps/S3/numbers.md`.

5. **Reading.** The test is weaker than hoped: on NovelHopQA the strict rule keeps base rates near 20%, and the names that can be swapped are main characters whose names have low weight, so swapping costs BM25 only 1.4 to 3.5 points. Field scoring (S1) protects against the swap on the probe build (drop 0 to 1.4 against BM25's 3.5), but the protection does not need the late records: frozen records already hold most aliases, consistent with the plan's caveat that the indexing model knows these famous aliases. The only stateful signal is in the expected direction and small: where the link is stated after the gold chunk, live beats frozen by +2.3 (S1) and +3.8 (S2) on the swapped question, with McNemar p of 0.25 and 0.06; where it is stated before, live is below frozen, which the memory cannot explain and which marks the noise level (each group has about 30 hits). The alias-swap set does not give real-text evidence of the stateful part at a usable level of confidence.

6. **Decision.** S3 is a test, not a method: no keep or drop. Alias-swap cells are filled in the results table (swapped HR@10 and drop). For S4 the alias-swap result is reported as "direction as expected where the link comes late, not significant".

7. **Cost.** 120 LLM calls (alias table, not index time), about 1.9 GPU hours on 4 A6000. Scoring: CPU, about 1 minute.

8. **Files and command.** `bash experiments/v2_steps/S3/run_all.sh` (mining is skipped if the raw replies exist; `run_mine.sh` and `run_mine.sh --pass2` run it on GPUs 0-3). Code: `experiments/v2_steps/S3/scripts/` (`mine_aliases.py`, `s3.py`, `s3_run.py`). Results: `results/v2_steps/S3/` (alias table, 50-row hand check, items, numbers). Cache: `/mnt/cache/taghavi/saadi_v2/S3/` (raw replies) and `runs/S3/`.

9. **Part 3, added 21 Dec (LLM-written questions; provisional labels).** The real questions barely depend on the swapped name (BM25 loses 1.4 points), so I ran the plan's part 3 even though there were more than 100 items. This was my decision, logged in PROGRESS.md. Qwen3.5-27B (non-thinking, not the indexing model) wrote one question from a gold sentence that uses form A, without seeing form B. Code then swapped the name and kept the item only if form B is absent from the gold chunk. The result is 202 questions written and **162 items from 52 pairs** (40 rejected: form missing or not a question).

   **How each pair was made.** Every pair comes from the mined alias table (part 1: quotes checked by code against the book). Each item is tagged `origin` = `real` (parts 1-2, a real NovelHopQA question swapped by code) or `part3` (LLM-written question, swapped by code). The same model also labelled each of the 66 verified pairs as the same person or not: 49 YES, 17 NO. **These labels are provisional** until Zeinab checks `results/v2_steps/S3/alias_check_50.md`; the "pair YES" columns depend on them.

   **Result (saved v1 NovelHopQA state, HR@10, original → swapped, drop):**

| Method | Real questions (286) | LLM-written (162) | All, pair YES (313, provisional) |
|---|---|---|---|
| BM25 | 20.6 → 19.2 (+1.4) | 69.1 → 44.4 (**+24.7**) | 40.6 → 28.4 (**+12.1**) |
| Contextual Retrieval | 23.1 → 20.3 (**+2.8**) | 69.1 → 46.9 (**+22.2**) | 41.5 → 30.7 (**+10.9**) |
| v1 | 22.0 → 19.9 (**+2.1**) | 70.4 → 39.5 (**+30.9**) | 41.5 → 26.5 (**+15.0**) |
| S1 / frozen | 22.0 → 19.6 / 23.1 → 19.6 | 67.3 → 48.8 (**+18.5**) / 67.3 → 49.4 (**+17.9**) | 40.9 → 31.9 / 40.9 → 31.6 |
| S2b / frozen | 22.0 → 19.6 / 22.7 → 19.2 | 66.0 → 48.8 (**+17.3**) / 66.0 → 47.5 (**+18.5**) | 40.3 → 31.9 / 40.6 → 30.7 |

   **Reading.** On questions where the name matters, the swap costs BM25 24.7 points. S1 and S2b lose 6 to 7 points less, and v1 loses 6 points more than BM25, because its memory channel is z-scored against the text. All pooled 448 items: drop of S2b minus drop of BM25 = -2.0 [-6.5, +1.5]; on the probe build, **-3.6 [-6.8, -1.6]**. But **frozen records protect as much as live ones**: live minus frozen on the swapped question is -0.6 (S1) and +1.3 (S2b) on the LLM-written items, and -0.2 / +0.7 on all items, all inside ±2. The protection comes from the name field holding both forms from the moment the record was written. The plan's caveat applies: the books are famous, so the indexing model knows the aliases. The alias-swap column of TABLE.md still reports the real questions (parts 1-2). Part 3 is reported here and in `results/v2_steps/S3/numbers.md`.

### S4 decision report (after S1 to S3)

Source: [S4_REPORT.md](S4_REPORT.md)

**Result: YELLOW.** Green fails, yellow passes on every check. By the plan: continue (S5, S6), and the alias-swap result becomes the real-text evidence. That evidence is weak (below). **Waiting for Zeinab's answer before S5.**

Primary setting (plan): BM25, S1 scoring with dev weights, S2 on (`s2_s1_hop_live`; frozen twin at the same λ). The gated hop S2b, kept by its own dev rule, is reported beside it. Numbers: `results/v2_steps/S4/decision_numbers.json` and `results/v2_steps/S4/s2b/decision_numbers.json` (code: `experiments/v2_steps/S4/scripts/s4.py`), all from runs computed once.

#### Green test (real data, test split, November bridge-query list): fails

Live minus frozen HR@10 on the bridge-query list; needs ≥ +1.0 with the document-level interval above zero after Holm on at least one dataset, and no dataset below -0.3 on all queries.

| Dataset | bridge queries (test) | S2 (primary): bridge | Holm p | all queries | S2b: bridge | S2b: all queries |
|---|---|---|---|---|---|---|
| MuSiQue-32K | 256 | **-2.3 [-4.5, -0.4]** | 0.08 | -0.3 | -1.2 [-3.1, +0.8] | +0.3 |
| QASPER-64K | 329 | +0.6 [-0.9, +2.1] | 1.00 | +1.0 | +1.2 [-0.3, +3.0] | +0.6 |
| NovelHopQA | 263 | +0.0 [-1.0, +1.1] | 1.00 | -1.1 | +0.4 [+0.0, +1.2] | +0.0 |

No dataset reaches +1.0 with an interval above zero. With the primary setting, the all-query no-harm line (-0.3) is also crossed (MuSiQue-32K -0.3, NovelHopQA -1.1). For reference, the same bridge list under S1 alone gives +0.8, +1.2 and +0.0, and under v1 +0.0, +0.6 and +0.4.

#### Yellow test (bridge probe, p1b state, cells 1-3, 90 personas): passes

| Check | Needed | S2 (primary) | S2b |
|---|---|---|---|
| live HR@10 | ≥ 15% | **42.2%** | 38.9% |
| live minus frozen | ≥ +10 | **+38.9** (McNemar p < 1e-9) | +35.6 |
| primary minus BM25 + RM3 | ≥ +8, p < 0.05 | **+38.9** (35 / 0 discordant, p = 6e-11) | +35.6 |
| cell 5 (no reveal) hits | ≤ 1 of 30 | **0** | 0 |

#### Alias-swap (S3), the real-text evidence for yellow

286 swapped questions on the 9 probe books with gold. The swap costs BM25 only 1.4 points on the saved state (base rate about 20%). Live minus frozen on the swapped question: where the link is stated after the gold chunk, S1 + hop +3.8 [+1.0, +9.1] (McNemar p = 0.06, 132 items); where it is stated before, -5.3 (p = 0.03, 114 items); over all items -0.3. The direction in the "after" group is the one the stateful memory predicts, but it is not significant and the "before" group shows noise of the same size. On the probe build the field scoring (S1, S2, S2b) halves the swap's cost compared with BM25 (drop difference -3.5 [-6.0, -1.0]), but the frozen records protect as much as the live ones.

#### What this means

- The memory reaches retrieval only through field scoring (S1): probe 3.3% (v1) → 24.4% (S1) → 42.2% (S2). That gain is all stateful on the probe (frozen 3.3%).
- On real data, the stateful part stays at about zero under every setting tried (v1, S1, five S1b variants, S2, S2b). The non-stateful gain of S1 is real (MuSiQue-32K +3.5 over v1, S2b +4.2) but S1 + RM3 matches it.
- The ungated hop makes live worse than frozen on MuSiQue-32K's bridge list (-2.3): the final records feed more distractor names into the hop. The gate (S2b) removes most of that (-1.2).

#### Recommendation (mine; the plan's rule says continue on yellow)

Continue with S5 as the plan says, measured on the probe and on alias-swap, because S5 changes when links form (the "after" group is where a gain should show). Run S6 after S5 on GPUs 0-3. Two needs from Zeinab before S5 can be judged: the 50-row alias hand check (`results/v2_steps/S3/alias_check_50.md`) and the 70 real-character pairs for S5's gate set (I will prepare the candidate sheet for labelling).

**Questions for Zeinab:** (1) Continue on yellow (S5, then S6)? (2) Primary setting for S5 and S6: S2 (plan) or S2b (kept by its own dev rule, no real-data cost)?

**Update, 21 Dec (new working mode).** I am no longer waiting for an answer after S4. Decision, logged in PROGRESS.md: continue on yellow, with S2b as the default hop. It keeps the probe gain (38.9% vs 3.3% frozen) and does not cost real data, whereas S2 costs MuSiQue 2.3 points live vs frozen on the bridge list. S3 part 3 adds this: on LLM-written questions where the name matters, field scoring protects against the swap (drop 17-18 vs BM25 24.7), but frozen records protect equally, so the alias-swap evidence supports the memory's fields, not the stateful part. Targets 2 and 3 (`results/v2_steps/T2/loop.md`, `results/v2_steps/T3/loop.md`) take this up.

### S5 report: identity at index time (target 4)

Source: [S5_REPORT.md](S5_REPORT.md)

1. **What changed.** S5 tested a short LLM check that decides whether two records name the same character (pending links instead of the model's NEW / SAME AS, plan part 3). Both offline gates of the plan failed, so the probe rebuild was not spent. Instead, an offline merge test on the 7 NovelHopQA dev books measured what identity merges do to retrieval at all.

2. **Expected movement (written before the runs).**
   - **Plan:** links on the probe from 24 to 32-40 of 90; at most 2 wrong in 30 audited real merges.
   - **Merge test** (`S5/loop.md`, before any number): the effect is below what 7 books can detect. Report identity value = A2 - A4, check value = A1 - A0, harm = A3 - A0. Close S5 with these numbers; do not spend the rebuild.

3. **Setup.**
   - Check model: Qwen3-30B-A3B-Instruct-2507 (the indexing model), greedy.
   - Provisional labels: Qwen3.5-27B, a different model; every number that uses them is **provisional**.
   - Scoring: S1 (`primary.json`, sha e9a96af7). Dev split only; no test number was printed for S5.
   - Loop: Claude idea agent plus a fresh Claude judge agent each round (Agent tool), 3 rounds. Dev variants tried for target 4: **8** (check v1, v2, v2 with an evidence gate, v3 passage; merge arms A1-A4).
   - Commit of this report: see the git log ("S5 report").

4. **Result.**

   **Offline gate of the plan** (probe pairs plus 1,325 real pairs with provisional labels):

   | Check | Probe recall (need >= 70%) | Wrong in first 40 real YES (need <= 4) | Hard negatives YES (need <= 2) | Gate |
   |---|---|---|---|---|
   | v1 (up to 3 pairs per call) | 24% | 6 | 1 | fail |
   | v2 (one pair, passage <= 700 chars) | 26% | 5 | 0 | fail |
   | v2 + evidence gate (no call without a causal co-mention) | 26% | 7 | - | fail |
   | v3 passage (co-mention sentences first; offline only) | passage holds both names for 42 of 50 probe pairs (v2: 25) | precision 0.65 against labels on 5,248 dev pairs | - | not a gate run |

   **Merge test**, 7 NovelHopQA dev books, S1 scoring:
   - 5,248 candidate pairs from a fixed token rule; 449 of 451 questions are touched.
   - Columns: HR@10 on all 451 questions; difference with its document-bootstrap interval; per-question sign-flip p; questions gained / lost.

   | Arm | Pairs merged | Records | HR@10 | vs | Difference | p | + / - |
   |---|---|---|---|---|---|---|---|
   | A0 no merge | 0 | 4,019 | 22.2 | | | | |
   | A1 check v3 says YES | 328 | 3,740 | 22.2 | A0 | +0.0 [-0.6, +0.6] | 1.0 | 2 / 2 |
   | A2 label SAME (provisional) | 255 | 3,794 | 21.5 | A0 | -0.7 [-1.5, +0.4] | 0.38 | 1 / 4 |
   | A3 all candidates | 5,248 | 2,947 | 21.5 | A0 | -0.7 [-1.9, +0.3] | 0.37 | 1 / 4 |
   | A4 placebo (DIFFERENT, matched on link counts) | 255 | 3,791 | 22.0 | A0 | -0.2 [-0.8, +0.6] | 1.0 | 1 / 2 |
   | **Identity value** A2 - A4 | | | | | **-0.4 [-1.5, +0.4]** | 0.62 | 1 / 3 |

5. **Reading.**
   - **The check:** it cannot reach the plan's gate. On the probe it misses most true pairs, because the evidence often isn't in the passage it sees (fixed in v3: 42 of 50). On real books its precision is about 0.65-0.73.
   - **The merges:** even "correct" merges do not help retrieval on real books. Merging the provisional SAME pairs moves 5 of 451 questions, 4 of them down, and is no better than merging matched DIFFERENT pairs.
   - **Why the 4 losses happen:** each one is about a main character: Betsy and Dolly in Anna Karenina, Marius in Les Misérables, Dorothea in Middlemarch. Merging pulled a hub record ("Anna's friend", "Mrs. Casaubon", "Dodo") into a name the question already uses. That record already links to hundreds of chunks, so the merge spreads its words over more chunks and dilutes the score.
   - **Why the probe is different:** there, identity helped because the second name was rare and late. NovelHopQA questions name characters as the text names them, so there is nothing for identity to bridge.
   - **Consistency with S2b:** this is the same reason the gated hop works only through records linked to at most 5 chunks.

6. **Decision.** S5 is **dropped**: both plan gates failed, and identity value = -0.4 on dev. The S5 probe rebuild was **not spent** (rebuild budget unchanged). The human audit sheet (`results/v2_steps/S5/audit_100.md`, 50 provisional YES and 50 NO, blind) is ready for Zeinab. If her labels change the precision a lot, the gate rows above are re-read; the merge test does not depend on them except arms A2 and A4.

7. **Cost.**
   - Check calls (Qwen3-30B, 4 GPUs):
     - v1: 1,971 calls (0.52M input / 14k output tokens, 128 s).
     - v2: 3,783 calls (1.00M / 7.6k, 181 s).
     - v3 on dev: 5,248 calls (1.32M / 10.5k, 198 s).
   - As an index-time step on the 7 dev books, v3 would add 5,248 short calls: about 0.7 per candidate record, and far below one call per chunk.
   - Provisional labels (Qwen3.5-27B): 6,573 pairs.
   - GPU time: about 1.5 hours in total, including model loading.

8. **Files and command.**
   - Scripts: `experiments/v2_steps/S5/scripts/`:
     - `s5_check.py --version v1|v2|v3 [--pairs dev_pairs.jsonl]`
     - `s5_gate.py`
     - `s5_replay.py`
     - `s5_dev_pairs.py`
     - `s5_label_provisional.py`
     - `s5_merge.py`
   - Results: `results/v2_steps/S5/`: `gate.json`, `gate_v2.json`, `replay.json`, `dev_pairs.jsonl`, `check_answers_v3_dev.jsonl`, `labels_provisional_dev.jsonl`, `merge_test.json`, `loop.md`.
   - Reproduce the merge test: `bash experiments/v2_steps/S5/run_dev_merge.sh` (GPUs 0-3, seed 42; about 40 minutes).

**Loop table**

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Reframe S5 as a precision filter | 8 | merged | - | merged into the merge test | - |
| Evidence gate (no call without a co-mention) | 7 | - | - | built (replay, free) | recall 26%, 7 wrong in 40: no better |
| Better passage (causal co-mention sentences) | 6 | 4 (as a rerun) | - | built offline (v3) | evidence in the passage 42/50 (v2: 25); dev precision 0.65 |
| Change the gate after two failures | 5 | - | - | dropped (honesty) | - |
| Pointer prompt + log-prob threshold | 4 | - | - | dropped | - |
| Write S5 up as negative + human audit sheet | - | 6 | - | built | `audit_100.md` |
| Fresh probe set | - | 2 | - | dropped | - |
| Offline merge test with placebo arm | - | (judge's proposal) | 6 | **built** (best score below 7, so one idea only) | identity value -0.4 [-1.5, +0.4] |

**Learned.** On real novels, identity merges touch main characters whose records are already hubs. A merge adds matches where the question's name already matches, so it dilutes the score rather than bridging. The memory's identity work can only pay off for rare, late-revealed names; the evaluation sets must contain such questions before any S5-like change can show anything.

### S6 report: read 500-token windows, retrieve 100-token chunks (target 5)

Source: [S6_REPORT.md](S6_REPORT.md)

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

#### Second loop: re-parse without the entity cap (S6u, no LLM call)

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

### S7 report: what the reader receives (target 7)

Source: [S7_REPORT.md](S7_REPORT.md)

1. **What changed.** Retrieval stays fixed; S7 changes only what the reader gets. On MuSiQue-32K (dev 279, test 621 questions), one reader (Qwen3-30B-A3B-Instruct-2507, greedy, seed 42, 64 tokens, the C5 prompt, SQuAD F1) receives contexts packed from each system's ranking at 3,000 tokens (and 1,000 as a control): ranked chunks as raw text ("plain"), or each chunk with its previous and next chunk ("nb"), or nb plus a one-line memory note per unit ("note", plan). The design came from a 3-round idea/judge loop (`S7/loop.md`, fresh Claude judge each round; best score 7) and was pre-registered in `S7/primary_S7.json` (sha 3585c864) before any reader call.

2. **Expected movement (written before the runs, from `primary_S7.json`).** C1 (S2b nb - CR nb): +1 to +2 F1. C2 (plain): +2 to +4. C3 (vs CR + RM3): 0 to +1.5. C4 (S2b vs S1, hop isolation): about 0. S6 within 1 F1 of CR: uncertain. Gold - top 10 on the all-gold subset: +10 to +15; gold + neighbours vs gold: about 0. Memory note: 0 to +1, likely dropped.

3. **Setup.** Rankings: S2b, S1, CR, CR + RM3 (T6 code), BM25, and S6 (test only, cost-matched cheap build). Same packer and token budget for every arm; an audit asserts that every non-note context is raw chunk text. Statistics: document bootstrap (10,000, seed 42), Holm over C1-C4, McNemar on coverage (all evidence in context). Note rule (plan, dev): keep the note only if note - no note >= +1 F1 with the interval above zero; CR's context as the note is its control. Variants tried on dev for this target: 2 packagings (plain, nb), 2 budgets, 2 notes, plus 2 exploratory note controls added after the dev results (placebo note from random records of the same document; CR note matched to the question).

4. **Result (F1, test printed once; dev in brackets).**

   | Contrast | Test | Dev | Coverage (test, all evidence in context) |
   |---|---|---|---|
   | **C1** S2b nb - CR nb (primary) | +0.85 [-0.71, +2.41], Holm p 0.84 | -0.19 | 51.7 vs 45.9, McNemar 60 vs 24, p < 0.001 |
   | **C2** S2b plain - CR plain | **+2.25 [+0.81, +3.76], Holm p 0.006** | +2.70 | 44.9 vs 33.2, 94 vs 21, p < 0.001 |
   | C3 S2b nb - CR + RM3 nb | +0.47 [-1.31, +2.23], Holm p 0.84 | +1.29 | 51.7 vs 48.6, 54 vs 35, p 0.06 |
   | C4 S2b nb - S1 nb | -0.61 [-1.85, +0.63], Holm p 0.84 | -1.49 | 51.7 vs 50.4 |
   | S6 nb - CR nb (non-inferiority, margin -1) | +2.06 [+0.68, +3.52]; one-sided lower bound +0.89: **non-inferior** | (no dev build) | 47.0 vs 45.9 |
   | Memory note: S2b note - S2b nb | **+2.0 [+0.3, +3.9]** | **+3.2 [+1.8, +4.8]** (kept by the plan rule) | same chunks |
   | CR note - CR nb (control) | +1.4 [-0.5, +3.2] | -2.6 | same chunks |
   | S2b note - CR note | +1.5 [-0.3, +3.6] | +5.7 | |
   | *Exploratory:* placebo note - S2b nb | +0.8 [-0.8, +2.2] | +0.4 | same chunks |
   | *Exploratory:* S2b note - placebo note | +1.2 [-0.7, +3.2] | +2.9 [+0.0, +6.1] | |
   | *Exploratory:* question-matched CR note - CR nb | +1.2 [-0.3, +2.7] | +0.6 | |
   | *Exploratory:* S2b note - question-matched CR note | +1.6 [-0.3, +3.7] | +2.5 [-0.1, +5.0] | |

   - **Reader ceiling (test):** gold chunks alone 39.0 F1; all of S2b's top 10 24.7. On the 98 questions with all gold in S2b's top 10: gold 55.4 vs top 10 43.7 (+11.7 [+6.2, +17.2]). Gold + neighbours vs gold: **-6.2 [-8.5, -3.9]** (expected about 0). Gold padded to 3,000 tokens with S2b's or CR's top non-gold chunks: 26.7 / 25.3, i.e. 12-14 F1 below gold alone, with all evidence present.
   - **Neighbours:** help BM25 (+1.8 [+0.4, +3.3]), not S2b (-0.3) or CR (+1.1, n.s.).
   - **By hops (C1):** 2-hop -0.1, 3-hop +1.2, 4-hop +1.4.
   - **Note audit (test, same code as dev):** 1 question has its answer in a note but in no shown chunk, and the note arm scored 0 on it. The note gain is on questions whose answer is in a shown chunk (+2.4, n 544). Memory notes are 206 tokens per context, CR notes 634.

5. **Reading.**
   - The memory ranking gives the reader better input than CR when chunks are shown as ranked (C2, +2.25 F1, Holm-significant, with all evidence in context for 44.9% of questions against 33.2%). Adding neighbours closes most of the coverage gap, and the F1 gap shrinks to +0.85, not significant. The hop adds nothing over S1 at the reader (C4).
   - The memory note passes the plan's dev rule and holds on test against no note (+2.0, interval above zero). On test it is not shown to beat a placebo note (+1.2) or a question-matched CR note (+1.6); half of its gain could come from the note format itself. The claim "the memory's content helps the reader" is therefore not supported at 95% on test.
   - The main reader loss is distraction, not retrieval: with all evidence present, 3,000 tokens of padding cost 12-14 F1, and even the gold chunks' own neighbours cost 6.
   - S6 (18% of v1's calls) is non-inferior to CR at the reader, and its interval is above zero. Superiority was not pre-registered, and S6 is 4.7 HR@10 below CR at retrieval, so this is reported as non-inferiority only.

6. **Decision.** Packaging: plain remains the default for S2b (nb gives no gain for S2b). The memory note is **kept** by the plan's dev rule, reported with its test result and the two exploratory controls that do not separate it from a placebo. C2 is the one significant reader result for the memory over CR.

7. **Cost.** No index-time calls (all rankings exist). Reader: 13,662 test prompts (22 conditions x 621) in 62 minutes, plus 1,242 exploratory prompts, on GPUs 0-3 (TP 4); dev 5,580 + 558 prompts. No LLM call at query-time retrieval.

8. **Files and command.** `bash experiments/v2_steps/S7/run_all.sh dev`, then `bash experiments/v2_steps/S7/run_rest.sh`, then `s7.py score --part test`, `s7_x.py --part dev_x|test_x`, `s7_audit.py --part dev|test`. Results: `results/v2_steps/S7/` (scores_{dev,test,dev_x,test_x}.json, note_audit_{dev,test}.json, loop.md, primary_S7.json). Contexts and answers: `/mnt/cache/taghavi/saadi_v2/S7/` (MANIFEST.md).

#### Second loop: the reader's distraction loss (no reader call spent)

- **Loop:** 3 rounds, one idea agent and a fresh judge each round (Agent tool); full record in `S7/loop2.md`. Best judge score 7 (round 1: sentence pruning with memory names), then 5 and 4 after critique; round 3: 5.
- **Free gate, sentence pruning (dev, `S7/prune_gate_dev.json`):** at 3K, pruning by memory names keeps the answer string in 77.8% of contexts against 86.0% for S2b plain, and does not lower the non-gold share (83.1% against 81.3%). It is no better than question terms (79.6%), and at about 1.7K no better than rank truncation (66.7% against 67.4%). The gate (within 5 points of S2b plain) failed; no reader call.
- **Offline evidence classifier (dev, `S7/cls_gate_dev.json`, `S7/cls_gate_strict_dev.json`):** on a memory-free base, memory features add **+0.043 [+0.032, +0.054] AUC** over string features (capitalised spans), so the memory carries evidence signal that strings do not. But S2b's ranking already uses it: S2b's rank alone (AUC 0.756) matches the classifier (0.754) and keeps more full chains at 1.5K (21.9% against 17.2%). Gate failed; no reader call.
- **Lesson:** the reader's 12-14 F1 distraction loss comes from passages that share the question's names; no name- or link-based filter separates them from the evidence without a judgement about the facts, which the rule against LLM calls at query time excludes. S7 is closed here.

### Target 2 report: the stateful gap on real data

Source: [T2_REPORT.md](T2_REPORT.md)

1. **Question.** On the bridge probe, the memory's live records lift HR@10 from 3.3% (frozen records) to about 40%. On real benchmarks, live minus frozen is about 0, which is the main reason the paper was rejected. Why, and can it change?

2. **Plain answer.**
   - **On the standard benchmarks the stateful gain cannot appear.** Even an oracle that gives the gold chunks their final records and every other chunk its frozen records gains at most +1.2 HR@10 on dev:

     | Dataset (dev) | Oracle minus frozen |
     |---|---|
     | MuSiQue-32K | +0.0 |
     | QASPER-64K | +1.2 [+0.2, +2.3] |
     | NovelHopQA | +0.9 [+0.2, +2.1] |
     | Probe | +21.1 |

   - **DetectiveQA does not show it either.** It is a real corpus built around late reveals: clues at a median 32% of each novel, the answer at 83%. On its dev novels, the oracle bound for clue recall is only **+2.2 [+0.2, +5.0]**, under the gate of +3.0 fixed before the build. Live minus frozen is **+0.1 [-1.4, +2.1]**.
   - **So the test build was not run** (the rebuild was saved). The stateful mechanism is real (the probe), but it needs queries that use information learned after the evidence passage. In the real data we tested, that information arrives as common words, not as rare names.

3. **Loop.** Each round used a Claude idea agent and a fresh Claude judge agent; the judge saw only the state, the constraints and the ideas (full log in `results/v2_steps/T2/loop.md`). Three rounds. Dev variants for target 2: 3 (the oracle bound on 3 datasets, the late-terms census, the DetectiveQA gate with 7 methods and 2 query forms). Rebuilds used: 1 (the DetectiveQA dev build, 8 novels, 1,048 chunks, 93 minutes on GPUs 0-3).

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Oracle headroom, then a census of late-only words | 7 | 7 | 6 | Run (free) | Oracle bound at most +1.2 on the benchmarks. Late-only capitalised names in gold-linked records on dev: MuSiQue 8 of 279 questions, QASPER 0 of 401, NovelHopQA 22 of 451 |
| A field for late descriptions | 4 | dropped | - | Dropped (the oracle bound caps it) | - |
| Retrospective re-reading pass | 5.5 | 3.5 | - | Dropped (the oracle bound caps it; it costs calls) | - |
| Placeholder records for unnamed mentions | - | 6.5 | 4 | Not run (its own gate needs more headroom than the census shows) | - |
| **Real reveal corpus: DetectiveQA clue retrieval** | 7.5 | 5.5 | **7** | **Built as a gated dev build; gate failed** | Clue recall@10, question only (dev, 71 questions, 8 novels): BM25 24.9, summary only 27.4, S1 live 27.5, S1 frozen 27.4, oracle 29.5, BM25+RM3 24.0, S1+RM3 28.4. Oracle minus frozen +2.2 [+0.2, +5.0] (gate +3.0): **fail**. With options: oracle +1.1, live minus frozen +0.3 |

4. **Expected movement (written before the build).** Oracle bound +3 to +8; live minus frozen +1 to +3; BM25 clue recall@10 under 25%. Observed: oracle +2.2, live minus frozen +0.1, BM25 24.9. The BM25 prediction was right; the two memory predictions were too high.

5. **Why it fails on DetectiveQA (`results/v2_steps/T2/dqa_late_terms.json`).**
   - In 61 of 71 dev questions, some question word is missing from the clue chunk's text.
   - Records linked to the clue chunk supply such a word early in 25 questions, and only late (after the chunk) in 14.
   - The late-only words are generic: "kill", "motive", "theft", "identity", "suggestion", "shoot".
   - The questions name the victim or the detective, who are known from the start, and ask for the culprit. The late reveal is the answer, not a word of the question.
   - BM25 gives the late words low weight, and they occur in many records. So the oracle gains little and the live records gain nothing.
   - On the probe the query uses the late-revealed name itself, which is rare and decisive.

6. **Controls in the same code.** BM25, summary-only, S1 frozen, S1 oracle, BM25 + RM3, S1 + RM3, all on the same build. Bootstrap over novels.
   - Secondary result: S1 live beats BM25 + RM3 on clue recall, +3.5 [+0.2, +7.2]. This comes from the records as a whole, not from their late state.

7. **Learned (input to the next loop).**
   - The memory's state matters only when a query uses a rare token (a name or an identity) that the text gives the passage only later.
   - Benchmarks, even detective novels, ask with early names and generic words. A stateful advantage would need queries written in the late vocabulary, which is what the probe and the alias-swap test do.
   - On the alias-swap test, frozen records already hold both names for well-known books (S3).
   - The honest claim is a mechanism shown on controlled data, plus no loss on real data.

8. **Files and command.** `experiments/v2_steps/T2/`:
   - `run_dqa_dev_build.sh` (GPUs 0-3, 93 min);
   - `scripts/dqa_prep.py`, `dqa_state.py --part dev`, `dqa_gate.py --part dev`, `dqa_late_terms.py`;
   - `oracle_headroom.py`, `diag_late_terms.py`.

   Results are in `results/v2_steps/T2/`. The test build (`run_dqa_test_build.sh`) is prepared but was not run.

### Target 3 report: why S1 + RM3 beats the memory hop on QASPER-64K, and a hop that works with RM3

Source: [T3_REPORT.md](T3_REPORT.md)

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

### Target 6 report: the tie with Contextual Retrieval

Source: [T6_REPORT.md](T6_REPORT.md)

1. **Question.** Is any v2 setting clearly ahead of Contextual Retrieval (CR) on real data? If not, say it plainly.

2. **Plain answer: no.** No v2 setting is clearly ahead of CR on real data.
   - **The earlier QASPER-64K gap was RM3's.** S1 + RM3 was +2.1 [+0.1, +4.1] over CR on QASPER-64K test, but RM3 lifts CR by the same amount (+2.1 [+0.7, +3.5] on test, +3.7 on dev).
   - **Against CR + RM3, the memory ties on every dataset** (test, printed once):

     | Dataset | S1 + RM3 minus CR + RM3 |
     |---|---|
     | MuSiQue-32K | +0.3 [-2.4, +2.8] |
     | QASPER-64K | +0.0 [-2.1, +2.1] |
     | NovelHopQA | -1.3 [-3.7, +1.2] |
     | LooGLE | +0.2 [-0.3, +0.7] |

   - **What can be claimed:** non-inferiority within margins fixed on dev. It holds for S1 + RM3, but only as an exploratory result, because its test numbers were seen before the margins were set (section 5). The memory's measured advantage stays on the synthetic probe with later-revealed names (42% against 3% for frozen records).

3. **Loop.** Each round used a Claude idea agent and a fresh Claude judge agent; the judge saw only the state, the constraints and the ideas. Three rounds, about 40 minutes. Dev variants tried for target 6: 7 (CR + RM3, BM25 + RM3, two RRF fusions, three hit unions), plus one subset diagnostic. Test was printed once, for the CR + RM3 control. The non-inferiority margins were hashed before any S6 test number.

| Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
|---|---|---|---|---|---|
| Fusion of memory and CR (RRF of CR+RM3 and S1+RM3) | 3 | dropped | - | Dropped: an ensemble of two indexes; the union of hits is kept as a diagnostic | Dev: RRF 82.4 / 27.7 / 22.2 against CR+RM3 83.2 / 29.4 / 21.1 (MuSiQue / QASPER / NovelHopQA). Hit unions on test beat the BM25+RM3 union control by **+3.9 [+2.4, +5.3]** (MuSiQue) and **+2.9 [+1.6, +4.4]** (QASPER): the memory and CR miss different questions |
| Index cost at matched calls (S6 against a CR-500 control) | 7 | merged into S6-ctx | 5 | Not built now (score below 7). The S6 build is queued; S6-ctx with a window-only ablation is the candidate if S6 holds | - |
| Books longer than CR's window | 6 | 7 (DetectiveQA) | 2 (NovelHopQA) | Dropped: the regime does not occur or cannot be tested | DetectiveQA novels are 61K-183K tokens, under the model's 262K window. NovelHopQA: 7 of 16 books exceed it, but on the 137 dev questions whose evidence spans CR segments every method scores 0% under the strict rule. Test has 45 such questions in 2 books, under the 80-question, 4-book bar fixed in round 3 |
| Lexical-gap subset | 4 | dropped | - | Dropped (reads as fishing under a full-set tie) | - |
| Non-inferiority against CR + RM3, pre-registered | 5 | 6 | **7** | **Built**: margins fixed on dev and hashed (`primary_T6_noninf.json`, sha256 1f3df262) | Exploratory (S1 + RM3, test already seen): non-inferior on MuSiQue-32K (diff +0.3, one-sided lower bound -1.9 > -3.71, Holm p 0.004) and QASPER-64K (+0.0, -1.7 > -1.86, Holm p 0.04). The confirmatory test is reserved for S6 + RM3 |

4. **Expected movement (written before the runs).**
   - Idea agent: RRF +1 to +2.5 over CR + RM3; union headroom +4 to +6.
   - Judge: S1 + RM3 likely non-inferior on MuSiQue-32K, borderline on QASPER-64K.
   - Observed: RRF gave no gain; the headroom was +3.9 / +6.2 on dev and +6.0 / +6.0 on test; non-inferiority went as the judge expected.

5. **Non-inferiority (pre-registered, `results/v2_steps/T6/primary_T6_noninf.json`).**
   - **Margins:** δ = half of the lower 95% bound of CR + RM3's gain over BM25 + RM3 on dev. That gives MuSiQue-32K 3.71 (dev gain +10.4, lower bound +7.4) and QASPER-64K 1.86 (gain +6.5, lower bound +3.7).
   - **NovelHopQA is descriptive only.** CR shows no gain over BM25 there (+0.0), so δ would be 0 and the test would mean nothing.
   - **Test rule:** one-sided, documents resampled, Holm over the two datasets.
   - **Primary system:** S6 + RM3, once its test build exists.

6. **Controls in the same code.** CR, CR + RM3, BM25 + RM3, S1 + RM3, union with BM25 + RM3, union with CR. The frozen and summary-only controls are in the table's control rows.

7. **Learned (input to the next loop).** CR and the memory are two forms of document expansion that tie on average but help different questions. Neither a rank fusion nor a feedback step captures that: the question-level complementarity is real but not yet usable without an LLM at query time. The one place the memory is structurally ahead, later-revealed identity, does not occur in these benchmarks (target 2), and the longer-than-window regime is untestable under the strict rule.

8. **Files and command.** `experiments/v2_steps/T6/scripts/`:
   - `t6_fusion.py --part dev|test`: CR + RM3, fusions, unions.
   - `t6_segments.py`: the window subsets.
   - `t6_noninf.py --margins | --evaluate STEP METHOD`.
   - `t6_vs_cr.py`.

   Results are in `results/v2_steps/T6/`. CPU only, about 25 minutes.

