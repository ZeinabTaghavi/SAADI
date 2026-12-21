# Target 3 (why S1 + RM3 beats the hop on QASPER-64K): loop log

## Step A. State
- Test HR@10 QASPER-64K: S1 + RM3 29.6, S2 (S1 + hop) 28.2, S2b 27.6, S1 27.9. The test gap RM3 minus S2b is +2.0.
- Dev diagnostic (`results/v2_steps/T3/diag_rm3_vs_hop.json`, S1 base, 401 dev queries):
  - RM3 moves only +6 / -4 queries into or out of the top 10 (net +0.5 points on dev).
  - The hop finds a pivot record in 262/401 questions, but the pivots are generic paper terms ("ml model", "eval split", "10 fold cv", "fig figref21"). Of the 2,076 names it adds, 614 (30%) occur in the gold text; of RM3's 3,208 words, 1,776 (55%) do.
  - QASPER questions rarely name an entity ("did they crowdsource annotations?", "Why does wider beam search hurt NMT?"); the answer is in the paper's own vocabulary, which RM3 takes from the top-10 chunks.
- MuSiQue-32K for contrast: hop pivots 244/279 on real entities (David Dacko, River Ekulu); RM3 +4 / -3.
Reading: on QASPER the hop has nothing to hop through. Its pivots are document-wide technical records, so it adds generic words in the wrong direction; RM3 adds the paper's own words from documents that already match.
