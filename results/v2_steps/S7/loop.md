# S7 (target 7) improvement loop

Agents: a Claude idea agent and a fresh Claude judge agent each round (Agent tool). The judge saw only the state, the constraints and the ideas. Ideation took about 35 minutes; the 30-minute time box was reached in round 3.

## State (21 Dec, 20:50)
- Plan: on MuSiQue-32K questions with all gold chunks in the top 10, the reader gets 30.0 F1 from the top 10 against 45.5 from the gold chunks alone.
- Plan change: each chunk with its two neighbours, plus a one-line memory note. Controls: BM25 and CR with the same packaging at 1,000 and 3,000 tokens. Keep the note only if it gives +1 F1 with an interval above zero.
- Retrieval: S2b HR@10 ties CR on test.

## Round 1
- **Ideas:**
  - 0: widened distractor diagnostic.
  - 1: memory-linkage precision cut.
  - 2: entity-coherent spans.
  - 3: bridge note against CR's note.
  - 4: chain layout with placebo.
  - 5: hop budget split.
- **Judge (fresh):** 1: 7, 0: 6.5, 2: 5, 3: 4.5, 4: 4, 5: 3.5.
- **Must-fix:** the same tokens and packaging in every arm; run gold arms on all questions; report results by hop.

## Round 2
- **Ideas:**
  - 0: gate (G1 / G2 / G3).
  - 1: coverage to F1 (S2b ±1 against CR ±1, with S1 ±1 and CR + PRF ±1).
  - 2: linkage cut with equal refill.
  - 3: entity-directed neighbours.
- **Judge (fresh):** 1: 7, 3: 6, 0: 5, 2: 4.
- **Must-fix:** add CR plain; pre-register discordant pairs; drop or limit the 1K budget.

## Free coverage sweep (dev, 3K, all evidence in context, %)

| System | Plain | ±1 | Entity-boundary neighbours |
|---|---|---|---|
| S2b | 42.3 | 48.7 | 43.7 |
| S1 | 39.4 | 48.7 | 43.0 |
| CR | 28.7 | 41.9 | 34.1 |
| CR + RM3 | 35.1 | 43.7 | 37.6 |
| BM25 | 23.3 | 39.8 | 30.1 |

- Entity-directed neighbours lose coverage against symmetric ±1 (idea 3 fails its gate).
- All evidence in the top 22: S2b 41.9, CR 29.0. Chunk-level recall: 77.4 against 70.9.

## Round 3
- **Final design:** A, coverage to F1 with pre-registered contrasts and discordant sets; B, a 2-condition noise ceiling.
- **Judge (fresh):** A: 6, B: 4.
- **Must-fix, applied:**
  1. Pre-registered contrasts with Holm correction, and a coverage McNemar test on test.
  2. Add the cheap S6 build as a cost-matched reader condition, with a non-inferiority margin of -1 F1 against CR (test only; S6 has no dev build).
  3. Report the discordant sets as mechanism only, with no pooled test.
  4. Packaging audit (raw chunk text only, tokens, distinct chunks, gold position), and a G2 arm filled from CR.
- **Kept by the plan's fixed rules:** the 1K controls and the note conditions.
- **Decision:** build the final design (`primary_S7.json`, sha 3585c864, written before any reader call). There was no 4th round: the best score across rounds was 7, and the time box was reached.
