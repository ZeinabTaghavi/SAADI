# RESUME (read this first after a restart)

Working mode: Zeinab's instruction of 21 Dec in ZEINABS_INSTRUCTIONS.md (never stop; idea/judge loop per target; 4 rebuilds allowed after a free check; nohup for long jobs).

## Running now (GPU queue, nohup)
- Queue runner: `experiments/v2_steps/gpu_queue.sh` (process `gpu_queue.sh`). Waiting commands: `/mnt/cache/taghavi/saadi_v2/gpu_queue.txt`; finished with exit codes: `/mnt/cache/taghavi/saadi_v2/gpu_queue.done`. Restart if dead: `nohup bash experiments/v2_steps/gpu_queue.sh > /mnt/cache/taghavi/saadi_v2/tmp/gpu_queue.out 2>&1 &`
- Order:
  1. Done: DetectiveQA dev build (gate failed), S5 check v2 + provisional labels + gates (failed).
  2. Done: S6 check build; gate passed (`results/v2_steps/S6/gate.json`); check cost model (`results/v2_steps/S6/cost_check.json`).
  3. Done: S5 merge test (`results/v2_steps/S5/merge_test.json`, `S5_REPORT.md`).
  4. Done: S6 test build (22 Dec 03:12), S6 scored and dropped (`S6_REPORT.md`).
  5. Done: S7 dev reader (22 Dec 03:51), `results/v2_steps/S7/scores_dev.json`, note audit `note_audit_dev.json`.
  6. Running (23 Dec 22:10): `experiments/v2_steps/S7/run_rest.sh` (exploratory note controls on dev, then the S7 test reader for the pre-registered conditions and the two exploratory controls). Logs `experiments/v2_steps/S7/logs/02_read_test*.log`. After it: `python experiments/v2_steps/S7/scripts/s7.py score --part test` (prints test once), score test_x the same way as dev_x, write `S7_REPORT.md` and TABLE rows.
- GPUs 4-7 are used by another project (not ours); disk is shared, so model loading can be slow.

## Session note
The session ended on 22 Dec and restarted on 23 Dec at 22:00; the hourly check cron lives in the session and must be recreated after a restart.

## Next actions, by target
1. Done (S3 part 3, S4 update).
2. Done (negative): DetectiveQA gate failed, no test build (`results/v2_steps/T2_REPORT.md`).
3. Done (`results/v2_steps/T3_REPORT.md`).
4. Done (dropped): `results/v2_steps/S5_REPORT.md`. Human audit sheet for Zeinab: `results/v2_steps/S5/audit_100.md`.
5. S6 done (dropped). Second S6 loop (no rebuild: recover record links) in progress; ideas in `results/v2_steps/S6/loop2.md` when written.
6. Target 6 loop done (`results/v2_steps/T6_REPORT.md`): no v2 setting ahead of CR + RM3; non-inferiority margins hashed; confirmatory test waits for S6 + RM3. S6-ctx (judge 5/10) only if S6 holds and time remains.
7. S7: loop done, design pre-registered (`results/v2_steps/S7/loop.md`, `primary_S7.json` sha 3585c864). After the dev reader: read `results/v2_steps/S7/scores_dev.json` (note keep rule on dev). After S6 test scoring (which writes runs/S6/musique_32k__s6_s2b_live): `python experiments/v2_steps/S7/scripts/s7.py prep --part test`, then queue `bash experiments/v2_steps/S7/run_all.sh test` (prints test once). Then `S7_REPORT.md` and TABLE row.

## Rebuild budget
4 rebuilds on GPUs 0-3. Used: 2 (DetectiveQA dev gate; S6 test build, after its check passed). Not spent: DetectiveQA test (gate failed), S5 probe rebuild (decided against).

## Final deliverables
`results/v2_steps/SUMMARY.md` (draft; finish after S5 and S6), REPORT.md (rebuilt by `python -m v2.report_md`), TABLE.md.
