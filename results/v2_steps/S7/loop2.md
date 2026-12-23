# S7 second loop: the reader's distraction loss

Agents: a Claude idea agent and a fresh Claude judge agent each round (Agent tool). The judge sees only the state, the constraints and the ideas.

## State (23 Dec, 23:58)
1. Target: reader F1 on MuSiQue-32K (Qwen3-30B-A3B-Instruct-2507, greedy, C5 prompt, SQuAD F1); dev 279 / test 621 questions; same reader and prompt as S7.
2. Current best: S2b ranking, neighbours, memory note, 3,000 tokens: dev 32.4 / test 27.2. CR with neighbours: 29.3 / 24.3. S2b plain: 28.2 / 25.5 (C2 +2.25 over CR plain on test, Holm p 0.006).
3. Ceiling (dev / test): gold chunks alone 42.3 / 39.0. Gold padded to 3,000 tokens with S2b's top non-gold chunks: 29.9 / 26.7 (all evidence present, -12 F1). Gold with its own neighbours: 37.8 / 32.9.
4. Coverage at 3,000 tokens (all evidence in context): S2b plain 42.3% dev, S2b with neighbours 48.7%, CR with neighbours 41.9%. At 1,000 tokens only 11.1%, and F1 falls to 22.2.
5. Tried and failed or not separated: neighbours (help BM25 and CR, not S2b); entity-boundary neighbours (lose coverage); the memory note (+3.2 dev, +2.0 test, but on test not separated from a random-record note, +1.2, or a question-matched CR note, +1.6).
6. Units are packed in rank order, not document order; chunks are 100 tokens; the memory has records (name, aliases, descriptions) linked to chunks, and a one-hop gated expansion (S2b).
7. Lesson so far: retrieval coverage is no longer the bottleneck at 3K; distractors are (12-14 F1 lost with all evidence present).
