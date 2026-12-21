# RESUME (read this first after a restart)

Working mode: Zeinab's instruction of 21 Dec in ZEINABS_INSTRUCTIONS.md (never stop; idea/judge loop per target; 4 rebuilds allowed after a free check; nohup for long jobs).

## Running now (GPU queue, nohup)
- Queue runner: `experiments/v2_steps/gpu_queue.sh` (process `gpu_queue.sh`). Waiting commands: `/mnt/cache/taghavi/saadi_v2/gpu_queue.txt`; finished with exit codes: `/mnt/cache/taghavi/saadi_v2/gpu_queue.done`. Restart if dead: `nohup bash experiments/v2_steps/gpu_queue.sh > /mnt/cache/taghavi/saadi_v2/tmp/gpu_queue.out 2>&1 &`
- Order:
  1. DetectiveQA dev build (target 2 gate, rebuild 1 of 4): `experiments/v2_steps/T2/run_dqa_dev_build.sh`, log `experiments/v2_steps/T2/logs/01_dqa_dev_build.log`.
  2. S5 check v2 + provisional labels (Qwen3.5-27B) + gates: `experiments/v2_steps/S5/run_check_v2.sh`, logs `experiments/v2_steps/S5/logs/04-07_*.log`.
  3. S6: check build on 2+2 dev documents, gate, then the test build only if the gate passes (rebuild 2 of 4): `experiments/v2_steps/S6/run_all.sh`, logs `experiments/v2_steps/S6/logs/`.
- GPUs 4-7 are used by another project (not ours); disk is shared, so model loading can be slow.

## Next actions, by target
1. Done (S3 part 3, S4 update).
2. After the DetectiveQA build: `python experiments/v2_steps/T2/scripts/dqa_state.py --part dev`, then `python experiments/v2_steps/T2/scripts/dqa_gate.py --part dev`. Gate rule in `results/v2_steps/T2/loop.md`. If it passes: test build of the 54 test novels (rebuild 3) and Contextual Retrieval in two settings.
3. Done (`results/v2_steps/T3_REPORT.md`).
4. S5: check v1 failed the probe-recall gate (24% after the family-D label fix). Read `results/v2_steps/S5/gate_v2.json` when the queue job ends. Build the S5 ledger changes only if the gate passes.
5. S6: after the queue job, if the test build ran: `python experiments/v2_steps/S6/scripts/s6_score.py --part test` (prints test once; settings hashed in `results/v2_steps/S6/primary_S6.json`), then `python experiments/v2_steps/T6/scripts/t6_noninf.py --evaluate S6 s6_s1_rm3 --label "S6 + RM3 (confirmatory)"`, then the cost model.
6. Target 6 loop done (`results/v2_steps/T6_REPORT.md`): no v2 setting ahead of CR + RM3; non-inferiority margins hashed; confirmatory test waits for S6 + RM3. S6-ctx (judge 5/10) only if S6 holds and time remains.
7. S7 only if time remains.

## Rebuild budget
4 rebuilds on GPUs 0-3. Used: 1 (DetectiveQA dev gate). Planned: S6 test build (2, only if its check passes).
