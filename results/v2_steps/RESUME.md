# RESUME (read this first after a restart)

Working mode: Zeinab's instruction of 21 Dec in ZEINABS_INSTRUCTIONS.md (never stop; idea/judge loop per target; 4 rebuilds allowed after a free check; nohup for long jobs).

## Running now
- Nothing. GPU queue runner `experiments/v2_steps/gpu_queue.sh` is alive and idle (queue file empty). Restart if dead: `nohup bash experiments/v2_steps/gpu_queue.sh > /mnt/cache/taghavi/saadi_v2/tmp/gpu_queue.out 2>&1 &`
- GPUs 4-7 are used by another project (not ours); disk is shared, so model loading can be slow.

## Session note
The session ended on 22 Dec and restarted on 23 Dec at 22:00; the hourly check cron lives in the session and must be recreated after a restart.

## State, by target (all 7 targets done on 23 Dec)
1. Done (S3 part 3, S4 update).
2. Done (negative): DetectiveQA gate failed (`T2_REPORT.md`). V1u (v1 states without the parser cap, zero calls): test null, live minus frozen still about 0 (`V1u_REPORT.md`).
3. Done (`T3_REPORT.md`).
4. Done (dropped): `S5_REPORT.md`. Human audit sheet for Zeinab: `results/v2_steps/S5/audit_100.md`.
5. Done (dropped): `S6_REPORT.md`, with the second loop (parser cap, S6u: -3.7 / -2.4; string links not kept).
6. Done (`T6_REPORT.md`): no v2 setting ahead of CR + RM3 at retrieval.
7. Done (`S7_REPORT.md`): C2 +2.25 F1 confirmed; C1 n.s.; note +2.0 on test, not separated from a placebo; S6 non-inferior at the reader.

## Next action
- S7 second loop (reader-side distraction: the largest remaining loss, 12-14 F1). Improvement loop (idea agent, fresh judge), dev only first; pre-register before any test print. Write `results/v2_steps/S7/loop2.md`.
- Then: final SUMMARY.md, mark Zeinab's 21 Dec entry done.

## Rebuild budget
4 rebuilds on GPUs 0-3. Used: 2 (DetectiveQA dev gate; S6 test build, after its check passed). Not spent: DetectiveQA test (gate failed), S5 probe rebuild (decided against).

## Final deliverables
`results/v2_steps/SUMMARY.md` (draft; finish after S5 and S6), REPORT.md (rebuilt by `python -m v2.report_md`), TABLE.md.
