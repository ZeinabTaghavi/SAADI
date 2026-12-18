# Flips between v1 fusion and S1 on NovelHopQA dev (HR@10)

S1 = `bm25f_live_item_idftext` at {'desc': 0.25, 'name': 1.0, 'sum': 0.6, 'text': 1.0}; 451 dev queries.

| group | n | query tokens | gold chunks | records linked to gold | max descriptions of a gold record | max chunks reached by a gold record | share of query tokens in gold text | record names in query | BM25 hit |
|---|---|---|---|---|---|---|---|---|---|
| lost (v1 hit, S1 miss) | 9 | 23 | 1.00 | 5 | 173 | 92 | 0.57 | 2.67 | 33% |
| gained (S1 hit, v1 miss) | 6 | 18 | 1.33 | 5 | 329 | 227 | 0.66 | 3.00 | 0% |
| both hit | 94 | 20 | 1.01 | 5 | 176 | 113 | 0.65 | 2.76 | 95% |
| both miss | 342 | 21 | 4.92 | 13 | 320 | 206 | 0.64 | 2.70 | 1% |

Medians, except gold chunks, overlap and names (means) and BM25 hit (share).

## Lost queries (v1 hit, S1 miss)

| doc | question | rank v1 | rank S1 | BM25 hit |
|---|---|---|---|---|
| B12 | What aspect of the boy's character makes his feelings towards her particularly serious according to Herbert? | 10 | 12 | no |
| B12 | Who is the person Old Orlick warns Abel Magwitch to be cautious of due to their threat of exposure and danger  | 8 | 30 | yes |
| B24 | What was Matthew Cuthbert supposed to be doing instead of listening to Anne's opinions about the ministers try | 10 | 44 | no |
| B24 | What action does Anne take to avoid Gilbert Blythe's triumph, despite her strong temptation regarding a new bo | 7 | 25 | yes |
| B42 | What change in perception did the sisters experience towards Fantine, and what prompted this change? | 8 | 19 | no |
| B42 | What is the relationship between Jean Valjean's role in Cosette's life and Marius's perception of divine inter | 9 | 19 | no |
| B15 | What action did she take after stopping and looking up quickly at him? | 7 | 14 | yes |
| B15 | What act of generosity does Raskolnikov perform that contrasts with Marmeladov's feeling of uselessness and fa | 8 | 14 | no |
| B05 | Who is feared to be responsible for writing the anonymous letter about Aglaya's communication with Nastasia Ph | 10 | 12 | no |

## Gained queries (S1 hit, v1 miss)

| doc | question | rank v1 | rank S1 | BM25 hit |
|---|---|---|---|---|
| B62 | What causes Anna to feel humiliated and exasperated in her interactions with Countess Lidia Ivanovna and her h | 22 | 2 | no |
| B42 | What realization led Thénardier to stop pursuing complaints about Cosette's disappearance? | 17 | 5 | no |
| B42 | What item was Fantine furious about potentially losing, which she believed would make her appearance horrible, | 23 | 10 | no |
| B54 | What prevented Lydgate from immediately pursuing his scientific ambitions and how did this relate to his relat | 15 | 8 | no |
| B15 | What effect did the vodka have on the man after he consumed it? | 25 | 6 | no |
| B15 | What realization does Raskolnikov have about Sonia's loyalty, and how is this connected to Svidrigaïlov's arra | 15 | 6 | no |

## Per document (dev)

| doc | queries | lost | gained |
|---|---|---|---|
| B05 | 22 | 1 | 0 |
| B12 | 61 | 2 | 0 |
| B15 | 75 | 2 | 2 |
| B24 | 65 | 2 | 0 |
| B42 | 70 | 2 | 2 |
| B54 | 74 | 0 | 1 |
| B62 | 84 | 0 | 1 |
