# SAADI v2: one-page summary (all targets done, 23 Dec 2026)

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
