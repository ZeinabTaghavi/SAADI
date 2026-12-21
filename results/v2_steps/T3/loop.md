# Target 3 (why S1 + RM3 beats the hop on QASPER-64K): loop log

## Step A. State
- Test HR@10 QASPER-64K: S1 + RM3 29.6, S2 (S1 + hop) 28.2, S2b 27.6, S1 27.9. The test gap RM3 minus S2b is +2.0.
- Dev diagnostic (`results/v2_steps/T3/diag_rm3_vs_hop.json`, S1 base, 401 dev queries):
  - RM3 moves only +6 / -4 queries into or out of the top 10 (net +0.5 points on dev).
  - The hop finds a pivot record in 262/401 questions, but the pivots are generic paper terms ("ml model", "eval split", "10 fold cv", "fig figref21"). Of the 2,076 names it adds, 614 (30%) occur in the gold text; of RM3's 3,208 words, 1,776 (55%) do.
  - QASPER questions rarely name an entity ("did they crowdsource annotations?", "Why does wider beam search hurt NMT?"); the answer is in the paper's own vocabulary, which RM3 takes from the top-10 chunks.
- MuSiQue-32K for contrast: hop pivots 244/279 on real entities (David Dacko, River Ekulu); RM3 +4 / -3.
Reading: on QASPER the hop has nothing to hop through. Its pivots are document-wide technical records, so it adds generic words in the wrong direction; RM3 adds the paper's own words from documents that already match.

## Round 1 (idea agent): 1 G-hop (pivot gated by specificity), 2 MRF (memory relevance feedback), 3 hop names filtered by agreement with the S1 top 20, 4 per-query router (hop + RM3 or RM3 only)
## Round 1 judge (fresh): G-hop 5, MRF 7, agreement filter 4, router 4
QASPER cannot detect gains below about 1.5-2 points with 16 test papers; frame it as "does no harm". MRF is the only idea that asks "is the memory better than plain feedback?"; its names may already sit in the top 10 (RM3 restricted to names); fair RM3 = same base, depth, token budget, lambda and tuning budget. The router is "the better tool per dataset" presented as routing.
## Round 2 (idea agent): 0 fixed test plan; 1 MRF-out (memory feedback, tokens absent from the top 10 only) with budget-matched RM3 and noun-phrase controls; 2 G-hop (df-gated pivots, FIGREF stripped at index time); 3 one fixed stack S1 + RM3 + G-hop
## Round 2 judge (fresh): test plan 7, G-hop 6.5, MRF-out 5.5, stack 5
The "out" restriction is an artefact (diversity); add a matched-idf random-token control; report MRF-all vs RM3 at equal budget as the main answer; pre-check: share of MRF tokens in the gold text, drop below about 30%. No idea here answers the stateful question: QASPER is the no-harm check.
## Round 3 (idea agent, final): G-hop (pivot df gate + idf gate, placeholder tokens stripped from pivot names), MRF-all vs budget-matched RM3 with a pre-check, fixed stack S1 + RM3 + hop (RM3 from the plain S1 ranking), fixed test plan
## Round 3 judge (fresh): G-hop 6 (use a document count, not a percentage: with 12-16 papers 5% and 10% are the same), stack 6 (both adoption tests pass almost automatically: a pass shows no harm, not synergy), test plan 7 (two-stage bootstrap by default)

## MRF pre-check (dev, QASPER-64K, T = 8, lambda 0.25; `results/v2_steps/T3/feedback_dev_T8_lam0.25.json`). Rule fixed by the round-2 judge before the run: drop MRF if under 30% of its tokens are in the gold text.
| Expansion (8 tokens) | HR@10 | tokens in gold text | vs S1 | vs RM3 |
|---|---|---|---|---|
| S1 (no expansion) | 26.9 | - | - | - |
| RM3 (text feedback) | 27.4 | 62% | +0.5 [-0.5, +2.0] | - |
| MRF-all (records of the top 10) | 25.7 | 16% | **-1.2 [-2.7, -0.2]** | **-1.7 [-3.9, -0.2]** |
| MRF on frozen records | 25.7 | 16% | -1.2 | -1.7 |
| MRF-out (tokens absent from the top 10; analysis) | 27.2 | 8% | +0.2 | -0.2 |
| random tokens, idf-matched to MRF-out (control) | 26.7 | 5% | -0.2 | -0.7 |
| MRF with shuffled record contents (control) | 27.7 | 3% | +0.7 | +0.2 |
| RM3 + MRF-all | 27.7 | 39% | +0.7 | +0.2 |
**MRF fails the pre-check (16% < 30%) and is dropped.** Record text is a poor feedback source for paper QA: it lowers HR@10 by 1.2, while shuffled record contents do not, so the harm comes from the records' own vocabulary (generic method words), not from adding words as such. Live = frozen, so nothing stateful is involved. Reading: on papers the memory helps through its links, not its vocabulary.
