# S7 second loop: the reader's distraction loss

Agents: a Claude idea agent and a fresh Claude judge agent each round (Agent tool). The judge sees only the state, the constraints and the ideas.

## State (23 Dec, 23:40)
1. Target: reader F1 on MuSiQue-32K (Qwen3-30B-A3B-Instruct-2507, greedy, C5 prompt, SQuAD F1); dev 279 / test 621 questions; same reader and prompt as S7.
2. Current best: S2b ranking, neighbours, memory note, 3,000 tokens: dev 32.4 / test 27.2. CR with neighbours: 29.3 / 24.3. S2b plain: 28.2 / 25.5 (C2 +2.25 over CR plain on test, Holm p 0.006).
3. Ceiling (dev / test): gold chunks alone 42.3 / 39.0. Gold padded to 3,000 tokens with S2b's top non-gold chunks: 29.9 / 26.7 (all evidence present, -12 F1). Gold with its own neighbours: 37.8 / 32.9.
4. Coverage at 3,000 tokens (all evidence in context): S2b plain 42.3% dev, S2b with neighbours 48.7%, CR with neighbours 41.9%. At 1,000 tokens only 11.1%, and F1 falls to 22.2.
5. Tried and failed or not separated: neighbours (help BM25 and CR, not S2b); entity-boundary neighbours (lose coverage); the memory note (+3.2 dev, +2.0 test, but on test not separated from a random-record note, +1.2, or a question-matched CR note, +1.6).
6. Units are packed in rank order, not document order; chunks are 100 tokens; the memory has records (name, aliases, descriptions) linked to chunks, and a one-hop gated expansion (S2b).
7. Lesson so far: retrieval coverage is no longer the bottleneck at 3K; distractors are (12-14 F1 lost with all evidence present).

## Round 1
- **Idea agent facts (read from the data):** 100-token chunks cut across MuSiQue paragraphs (9% contain a newline), so a chunk mixes 2-3 fragments; a chunk links to 3.7 records, a record to 1.5 chunks; gold with its own neighbours loses 4.5 F1 on dev.
- **Ideas:**
  1. Sentence pruning with memory names (question-matched records and S2b hop names), then refill to 3K; 2x2 {S2b, CR} x {memory names, question terms}, plus a random-name placebo.
  2. Keep only chunks connected to seed chunks through shared records (variable length, floor 1.5K); control: string links on both rankings, token-matched random drop.
  3. Small evidence classifier on memory features, grouped 5-fold on dev; control: non-memory features only.
  4. Order only, same chunks: rank, reverse rank, document order, memory chain order.
- **Avoid (idea agent):** filtering by the "[Document k/20]" headers would be a gain by construction.
- **Judge (fresh):** 1: 7, 2: 5, 3: 5, 4: 3.
- **Must-fix:** for idea 1, match the keep rate across keep-sets before refill (same kept tokens per question; the placebo sampled to the same rate), log dev evidence-sentence recall per arm (diagnostic only), and add one no-refill arm. For idea 2, a rank-truncation control at the same length, and report the share of kept tokens from links against the floor. For idea 3, a control with string equivalents of the memory features, not just without them. Idea 4 only as an add-on to the winner.
- **Free check (dev, S2b plain 3K, no reader call):** share of words kept / answer string kept when present: memory names 48.5% / 67.9%; memory names without hop names 47.0% / 60.0%; question terms (>= 2) 42.3% / 55.4%; union 59.3% / 77.1% (n 240).

## Round 2
- **Ideas (revised):**
  - A: budget-filled sentence pruning over a pool. S2b's top 3 chunks whole; a pool of the next ranked chunks up to 6,000 raw tokens split into sentences (continuations attached); score 2 x question-matched record name + 1 x hop name + 1 x (>= 2 question terms); sentences taken by score until 3,000 tokens (equal tokens per arm by construction; zero-score sentences still fill). Arms: memory, random-name placebo, question terms only, the same on CR, a no-refill arm and a rank-truncation control at its length. Pre-registered P1 (memory content) s2b_pm - s2b_pr and P2 (pruning) s2b_pm - s2b_plain_3000, Holm over 2. Gate before the reader: answer string kept within 5 points of S2b plain.
  - B: the same pruning on a neighbour pool (each chunk with its neighbours), memory and placebo; against S2b nb.
- **Judge (fresh):** A: 5, B: 4. Critique: at a fixed 3K budget the refill brings back name-sharing sentences, which are MuSiQue's hardest distractors (realistic P2 0 to +2); P1 against random names is a strawman (any question-related signal beats noise). Must-fix: a same-pool control (a deeper pool alone may help); the memory scorer against a strong generic sentence scorer with the same score levels, on both pools; a hop-name ablation (the only distinctive signal in the free check); a shorter hard-pruned budget (about 1.5K) with matched truncation on both rankings; fix sentence fragments at chunk edges; plan for a null P1 (power 30-50% on test). B only if A's P2 is positive on dev.
- **Free gate for idea A (dev, no reader call; `S7/prune_gate_dev.json`):**

  | Arm | Tokens | Answer string in context | Gold-chunk words kept | Non-gold share |
  |---|---|---|---|---|
  | S2b plain 3K | 2,978 | 86.0% | 77.7% | 81.3% |
  | S2b pruned, memory (pm) | 2,996 | 77.8% | 71.1% | 83.1% |
  | S2b pruned, question terms (pq) | 2,996 | 79.6% | 73.8% | 82.5% |
  | S2b pruned, random names (pr) | 2,996 | 69.9% | 62.8% | 85.1% |
  | CR plain 3K | 2,983 | 74.9% | 71.3% | 83.0% |
  | CR pruned, memory / question terms | 2,996 | 72.4% / 72.4% | 67.3% / 67.9% | 84.0% / 83.9% |
  | S2b memory-pruned, no refill | 1,689 | 66.7% | 59.6% | 75.6% |
  | S2b truncated by rank to the same length | 1,621 | 67.4% | 63.0% | 73.3% |
  | S2b nb 3K / nb pruned memory / nb pruned random | 2,925 / 2,995 / 2,995 | 88.2% / 80.6% / 74.6% | 95.2% / 73.0% / 64.0% | 63.7% / 82.9% / 85.0% |

  - **Gate failed** (pre-set: pruned memory arm within 5 points of S2b plain's answer retention; it is 8.2 points below). Pruning does not even lower the non-gold share (83.1% against 81.3%): the refill from a deeper pool brings back as many distractor words as it removes. At matched short length, memory pruning is no better than rank truncation (66.7% against 67.4%). The memory keep-set is not better than question terms (77.8% against 79.6%). No reader call spent on A or B.

## Round 3
- **Idea agent:** no context-only idea is worth a reader run. Lessons from the gate: (1) MuSiQue's distractors share the question's names, so name matching marks distractors and evidence alike; (2) the round-2 free-check gap (memory names 67.9% vs question terms 55.4%) was mostly a keep-rate effect; (3) the share of off-topic words is not what costs F1 (neighbours cut it from 81% to 64% for +0.9 F1); (4) shorter contexts lose evidence faster than distractors. Optional offline check: a chunk-level evidence classifier (memory vs string features), reader run only if memory AUC >= string + 0.03, answer kept at 1.5K >= rank truncation + 5, non-gold share <= truncation - 10.
- **Offline check as proposed (run before the judge's answer; `S7/cls_gate_dev.json`):** out-of-fold AUC base 0.763, string 0.774, memory 0.786, both 0.789, rank only 0.756. At 1.5K: answer kept rank 65.9%, memory 69.2%, string 65.9%; all evidence 21.9 / 22.2 / 20.4%; non-gold share 72.1 / 71.4 / 71.7%. **Gate failed** (AUC +0.012, answer +3.3, non-gold -0.7).
- **Judge (fresh):** 5. Must-fix: make the comparison incremental (string vs string + memory) with a memory-free base (rank and score from plain BM25, not S2b's BM25F), leave-one-document-out, C = 1, bootstrap CI over questions, gate on the CI lower bound; replace answer retention with full-chain recall (all evidence in context) at 1.5K against rank truncation at matched tokens; non-gold share secondary.
- **Strict check, thresholds fixed here before running:** reader run only if (i) the AUC gain of string + memory over string has a 95% bootstrap lower bound (questions resampled, 2,000 draws, seed 42) above 0, and (ii) full-chain recall at 1.5K with string + memory is at least 5 points above S2b rank truncation at matched tokens.
- **Strict check result (`S7/cls_gate_strict_dev.json`):** AUC with a memory-free base (plain BM25 rank, question-term overlap): base 0.690, string 0.711, memory 0.749, string + memory 0.754; S2b's own rank alone 0.756. **Memory features add +0.043 [+0.032, +0.054] AUC over string features.** Full-chain recall at 1.5K: S2b rank truncation 21.9%, classifier (string + memory) 17.2%, string only 12.2%. **Gate failed** on (ii) (-4.7 points). No reader call.

## Decision and lesson
- **Loop table:**

  | Idea | Round 1 | Round 2 | Round 3 | Decision | Result |
  |---|---|---|---|---|---|
  | Sentence pruning with memory names, refill (A) | 7 | 5 | - | free gate run; failed | answer retention -8.2 vs S2b plain; non-gold share not lowered; no reader call |
  | Pruning on a neighbour pool (B) | (with A) | 4 | - | free gate run; failed | answer retention 80.6% vs 88.2% for S2b nb |
  | Record-connected chunks | 5 | - | - | dropped (rank truncation in disguise, sparse graph) | - |
  | Evidence classifier (memory vs string features) | 5 | - | 5 | offline check, both versions; failed | memory adds +0.043 AUC over strings, but S2b's rank already matches the classifier, and loses no full-chain recall to it |
  | Order only | 3 | - | - | dropped (below the noise) | - |

- **Dev variants tried for this loop:** 0 reader conditions; 2 free gates (12 packed arms) and 2 offline classifier checks.
- **Lesson:** the memory carries evidence signal that string features do not (+0.043 AUC), but S2b's ranking already uses it; on MuSiQue the remaining distraction comes from look-alike passages that share the question's names, and no name- or link-based filter separates them from the evidence. Reducing that loss needs a judgement about which facts answer the question, which our no-LLM-at-query-time rule excludes.
