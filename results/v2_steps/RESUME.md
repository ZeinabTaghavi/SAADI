# RESUME (read this first after a restart)

Working mode: Zeinab's instruction of 21 Dec in ZEINABS_INSTRUCTIONS.md (never stop; idea/judge loop per target; 4 rebuilds allowed after a free check; nohup for long jobs).

## Running now (GPU queue, nohup)
- Queue runner: `experiments/v2_steps/gpu_queue.sh` (process `gpu_queue.sh`). Waiting commands: `/mnt/cache/taghavi/saadi_v2/gpu_queue.txt`; finished with exit codes: `/mnt/cache/taghavi/saadi_v2/gpu_queue.done`. Restart if dead: `nohup bash experiments/v2_steps/gpu_queue.sh > /mnt/cache/taghavi/saadi_v2/tmp/gpu_queue.out 2>&1 &`
- Order:
  1. Done: DetectiveQA dev build (gate failed), S5 check v2 + provisional labels + gates (failed).
  2. Running: S6 (`experiments/v2_steps/S6/run_all.sh`): check build on 2+2 dev documents with profile `s6_w500` (published + output budget 8192), mapping, gate, then the test build only if the gate passes (rebuild 2 of 4). Logs `experiments/v2_steps/S6/logs/`, token ledger `/mnt/cache/taghavi/saadi_v2/s6/usage_*.jsonl`.
  3. Queued: S5 merge test GPU part (`experiments/v2_steps/S5/run_dev_merge.sh`: check v3 and Qwen3.5-27B labels on the 5,248 dev candidate pairs, then `s5_merge.py`), logs `experiments/v2_steps/S5/logs/08-11_*.log`.
- GPUs 4-7 are used by another project (not ours); disk is shared, so model loading can be slow.

## Next actions, by target
1. Done (S3 part 3, S4 update).
2. Done (negative): DetectiveQA gate failed, no test build (`results/v2_steps/T2_REPORT.md`).
3. Done (`results/v2_steps/T3_REPORT.md`).
4. S5: both check gates failed; loop done (`results/v2_steps/S5/loop.md`). No probe rebuild for S5 (decided before numbers). When `run_dev_merge.sh` ends: read `results/v2_steps/S5/merge_test.json`, write `S5_REPORT.md` (arms A0-A4, identity value A2-A4, check value A1-A0), TABLE row. Human audit sheet for Zeinab: `results/v2_steps/S5/audit_100.md`.
5. S6: after the queue job, if the test build ran: `python experiments/v2_steps/S6/scripts/s6_score.py --part test` (prints test once; settings hashed in `results/v2_steps/S6/primary_S6.json`), then `python experiments/v2_steps/T6/scripts/t6_noninf.py --evaluate S6 s6_s1_rm3 --label "S6 + RM3 (confirmatory)"`, then the cost model.
6. Target 6 loop done (`results/v2_steps/T6_REPORT.md`): no v2 setting ahead of CR + RM3; non-inferiority margins hashed; confirmatory test waits for S6 + RM3. S6-ctx (judge 5/10) only if S6 holds and time remains.
7. S7 only if time remains.

## Rebuild budget
4 rebuilds on GPUs 0-3. Used: 1 (DetectiveQA dev gate). Planned: S6 test build (2, only if its check passes). Not spent: DetectiveQA test (gate failed), S5 probe rebuild (decided against).

## Final deliverables
`results/v2_steps/SUMMARY.md` (draft; finish after S5 and S6), REPORT.md (rebuilt by `python -m v2.report_md`), TABLE.md.
