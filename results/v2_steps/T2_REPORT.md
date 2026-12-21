# Target 2 report: the stateful gap on real data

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
