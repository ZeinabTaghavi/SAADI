# S5 before the build: why the far reveal fails, and why joins do not become links (from saved run 1b records)

Source: `outputs/method_update/p1b_ledger/per_persona.jsonl` (run 1b), cells 1-3, 90 personas. Read only, no LLM.

**Per cell** (personas / earlier record in the prompt at the reveal / joined when both forms present / gold chunk linked to the record holding both forms / HR@10 live under v1):

| cell | personas | record in prompt | joined | gold linked | hit@10 (v1) |
|---|---|---|---|---|---|
| 1 (near) | 30 | 27 | 20 | 23 | 3 |
| 2 (mid) | 30 | 24 | 17 | 23 | 1 |
| 3 (far) | 30 | 17 | 14 | 20 | 1 |

**Cell 3, record in the prompt (17):** the model saw the form-1 record and still did not join in 14: 8 never joined (form 2 answered NEW, no trace of form 1 in the new record) and 6 went the wrong way (form 2 became a new record that holds form 1 in its description or aliases); 3 joined correctly. The 6 wrong-direction cases are exactly S5 part 1 (a NEW record whose description names a shown record becomes a pending link); the 8 need part 2 or the check itself, since nothing in the NEW record points back.

**Joined but the gold chunk not linked (12 of 51 joins in cells 1-3):** 9 of 12 are duplicate records on the title: the gold chunk ("Doctor Sinchipuma had lived in Gavelhall") created a titled record, the reveal ("Maysunah's family name was Sinchipuma") created or joined an untitled one, and the join went to the untitled record, so the gold chunk stays linked to the titled duplicate (examples: Doctor Sinchipuma / Sinchipuma, Madame Saarijarvi / Saarijarvi, Professor Quispellan / Quispellan). 3 of 12: the gold chunk is linked to no record holding form 1. S5 part 4 (same-name pairs through the check and the ID redirect table) addresses the 9; a deterministic rule (title-stripped equality, no title conflict, both persons) would join them without an LLM call.

(The plan quotes "34 joins give 24 links" from run 1b's report with its own definition; with the definitions above the counts are 51 joins and 39 gold links over cells 1-3, and the loss has the same main cause.)
