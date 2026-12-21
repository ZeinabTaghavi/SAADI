# Target 2 (stateful gap on real data): improvement loop log

Agents: idea agent and judge agent are separate sub-agents (Claude Agent tool); a new judge agent is started each round and receives only the state, the constraints and the ideas.

## Step A. State (dev diagnostics, no test)
- Live minus frozen on real test data within ±1.2 under every scoring tried (v1, S1, 6 S1 variants, S2, S2b); probe 42.2% live vs 3.3% frozen.
- Dev diagnostic (`results/v2_steps/T2/diag_late_terms.json`): queries with a capitalized name missing from the gold chunk text that only LATE fields of the gold chunk's records supply: MuSiQue-32K 8/279, QASPER-64K 0/401, NovelHopQA 22/451; most other late-only matches are generic words (county, use, evaluate, reason). On the probe, 32/90 queries have a late-only word, and on those live minus frozen is +59 [+41, +75].
- Tried and failed: complementary credit, link strength, query-adaptive weight, entity-first, learned fusion, ungated hop.

## Round 1, ideas (idea agent)
1. Oracle headroom bound + live-minus-frozen stratified by gold position (fifths).
2. Separate "late names" field (names/aliases added after the chunk), weight fixed to the name weight, capitalized and rare tokens only.
3. Retrospective "outcome" description per record after reading the whole document (one call per record; 1 rebuild); control: document-level summary attached to all chunks.
4. Real late-reveal corpus (DetectiveQA / NovelQA character questions) with frozen settings; subset chosen by a memory-blind rule.

## Round 1, judge (fresh agent): 1: 7/10, 2: 4/10, 3: 5.5/10, 4: 7.5/10
Critique in short: (1) a diagnostic, loose upper bound (distractors get no late terms), bins underpowered; (2) re-weights information already in the name field, ceiling ~+0.5; (3) partly "more text" by construction, needs a frozen retrospective of equal length, close to RAPTOR/CR; (4) the only idea that attacks the rejection directly; risks: gold alignment, pronoun vs alias, CR may close the gap; gate it with idea 1's oracle.

## Idea 1 run (dev, query time, free): oracle headroom under S1 (`results/v2_steps/T2/oracle_headroom.json`)
| Dev set | live | frozen | oracle (late records on gold chunks only) | oracle - frozen | live - frozen |
|---|---|---|---|---|---|
| MuSiQue-32K (279) | 82.1 | 82.1 | 82.1 | +0.0 | +0.0 |
| QASPER-64K (401) | 26.9 | 26.4 | 27.7 | **+1.2 [+0.2, +2.3]** | +0.5 |
| NovelHopQA (451) | 22.2 | 22.2 | 23.1 | **+0.9 [+0.2, +2.1]** | +0.0 |
| Probe p1b, cells 1-3 (90) | 24.4 | 3.3 | 24.4 | **+21.1** | **+21.1** |
Upper bound of what the records' later information can do for the gold chunk on these benchmarks: about 1 point. The rejection reason is a property of the benchmarks, not only of the scoring.

## Round 2, ideas (idea agent, revised after the judge and the oracle bound)
- R1. Headroom census over public long-document QA sets: late-first-mention rate (a name in the question first appears after the gold evidence), memory-free, fixed scope rule; validated against the measured oracle bound.
- R2. Build on the best real reveal corpus (likely DetectiveQA), gated by R1 (rate >= 10%) and by an oracle bound >= +3 on a 3-document partial build; full question set, settings fixed from old dev; controls frozen, RM3, CR.
- R3. Raise the bound: placeholder records for unnamed mentions ("the stranger"), resolved later in the same per-chunk call; frozen keeps them unresolved; gate: oracle bound on NovelHopQA from +0.9 to >= +2.5 on a 10-document dev partial build; control: off-the-shelf coreference.
- R4. Retrospective field with equal text on both sides (live vs frozen retrospective), only if R3 passes.

Fact found while the round-2 judge ran: DetectiveQA (Phospheneser/DetectiveQA, public) has 62 English novels (median 66,775 words) and 600 questions (154 human, 446 AI-supported annotations) with clue paragraph positions (median 7 clues) and the answer position. In 587 of 600 questions the answer is revealed after every clue; clues sit at a median 32% of the book, the answer at 83%. The English text is a translation with inconsistent names ("Polo" for Poirot).

## Round 2, judge (fresh agent): R1 7, R3 6.5, R2 5.5, R4 3.5
R1: the proxy must require co-reference with a gold-chunk entity; only sets with evidence positions count. R2: +2 to +4 optimistic; detective reveals are about the answer, so any gain is "late descriptions"; 3-document oracle too noisy. R3: novel but close to delayed coreference; needs a free coreference count first. R4: a control, fold into R3.

## Round 3, ideas (idea agent, final)
- F1. Placeholder records for unnamed mentions; gate: fastcoref on NovelHopQA dev, (a) gold chunk names the query entity only by pronoun/description >= 5%, (b) its first name-bearing mention comes after the gold chunk >= 2%.
- F2. Clue retrieval on DetectiveQA; 8 dev novels fixed with seed 0; gate: oracle bound on a dev build >= +3.0 with CI lower bound > 0; CR in two settings.
- F3. Coreference/headroom census over MuSiQue, QASPER, NovelHopQA, DetectiveQA, LooGLE.

## Round 3, judge (fresh agent): F1 4, F2 7, F3 6
- F1: (b) is likely 1-3%; ceiling about 1 point; whole-document coreference control will likely match it. Raise gate (b) to >= 5%.
- F2: the only idea with the probe's information order in real data. Bootstrap over novels, not questions. Recall over unique clue chunks, answer chunk excluded. Split the gain by edit type (alias vs description). Query without options (options name the culprit, which only live records hold: partly by construction); question + options as a fixed secondary result.
- CR control: equal budgets, CR-prefix = 32K tokens before the chunk vs CR-full = 16K before + 16K from the end; report tokens read.
- F3: define "visible only after the gold chunk" from SAADI's own build logs; write predictions first.

## Scores per round (target 2)
| Idea | R1 | R2 | R3 | Decision |
|---|---|---|---|---|
| Oracle headroom (1, then R1/F3 census) | 7 | 7 | 6 | Run (free). Oracle done on dev: bound about +1 on the three benchmarks. |
| Late-names field (2) | 4 | dropped | - | Dropped (re-weights information already present). |
| Retrospective field (3 / R4) | 5.5 | 3.5 | folded | Dropped as a method; kept as the equal-length control idea. |
| Real reveal corpus (4 / R2 / F2) | 7.5 | 5.5 | 7 | **Build: DetectiveQA dev partial build as the free gate.** |
| Placeholder records (R3 / F1) | - | 6.5 | 4 | Only if F3 shows NovelHopQA (b) >= 5%. |

## F2 gate, fixed before the build (written 21 Dec, before any DetectiveQA number)
- Data: `results/v2_steps/T2/dqa_split.json` (dev novels 114, 128, 138, 142, 144, 241, 33, 87; 74 dev questions, 24 human; test 54 novels, 522 questions; qa_all sha256 cab7bd08... (options text added to each question before the build)).
- Query: question text only. Secondary, fixed: question + options.
- Gold: unique chunks holding a clue paragraph, minus the chunk holding the answer paragraph. Metric: clue recall@10 (mean share of gold chunks in the top 10); secondary: hit@10 (any gold chunk in the top 10).
- Scoring: S1 (primary.json), unchanged; live vs frozen from the same build; oracle = frozen everywhere, live on gold chunks.
- Gate: oracle minus frozen recall@10 >= +3.0 with the 95% interval (bootstrap over novels, 10,000 resamples, seed 42) above 0. Pass: full test build (counts as a rebuild). Fail: report it and stop F2.
- Predictions: oracle bound +3 to +8; live minus frozen +1 to +3; BM25 recall@10 below 25% (questions such as "Who is the murderer?" carry few words).

## F2 result (21 Dec, 18:40): gate FAILED. Oracle minus frozen clue recall@10 +2.2 [+0.2, +5.0] (< +3.0); live minus frozen +0.1. Test build not run. Late-only words are generic (kill, motive, theft). Report: results/v2_steps/T2_REPORT.md.
