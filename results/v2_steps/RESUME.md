# RESUME (read this first after a restart)

Updated: see the commit time. Working mode: Zeinab's instruction of 21 Dec in ZEINABS_INSTRUCTIONS.md (never stop; improvement loop per target; 4 rebuilds allowed after a free check).

## Running now
- GPU queue on GPUs 0-3, started with nohup: `experiments/v2_steps/gpu_queue.sh` (process `gpu_queue.sh`). Commands waiting: `/mnt/cache/taghavi/saadi_v2/gpu_queue.txt`; finished, with exit codes: `/mnt/cache/taghavi/saadi_v2/gpu_queue.done`. If it is not running: `nohup bash experiments/v2_steps/gpu_queue.sh > /mnt/cache/taghavi/saadi_v2/tmp/gpu_queue.out 2>&1 &`
  1. S3 part 3 (LLM-written swap questions + provisional alias labels), log `experiments/v2_steps/S3/logs/06_part3_gen.log`.
  2. S5 offline identity check, logs `experiments/v2_steps/S5/logs/0[1-3]_*.log` (Qwen3-30B download is complete).
  3. DetectiveQA dev build (target 2, F2 gate, rebuild 1 of 4): `experiments/v2_steps/T2/run_dqa_dev_build.sh`, log `experiments/v2_steps/T2/logs/01_dqa_dev_build.log`, output `/mnt/cache/taghavi/saadi_v2/builds/detectiveqa_dev`. Resumable: rerun the script.

## Targets (order) and state
1. S3 + S4: S3 done (286 items), S4 report written (yellow). Part 3 running to add LLM-written items; then rerun `s3.py run/report` with both item sets.
2. Stateful gap on real data: loop 1 done (3 rounds, `results/v2_steps/T2/loop.md`). Oracle bound about +1 on the three benchmarks. F2 gate fixed in loop.md; next: extract the DetectiveQA dev state (add a registry entry), score live / frozen / oracle under S1, decide the gate. Also F3 census (CPU).
3. S1 + RM3 vs the hop on QASPER-64K: dev diagnostic done (`results/v2_steps/T3/loop.md`); next the idea loop.
4. S5 (gate pending the offline check; real-pair labels provisional from Qwen3.5-27B).
5. S6. 6. Tie with Contextual Retrieval. 7. S7.

## Rebuild budget
4 rebuilds on GPUs 0-3; used: 1 (DetectiveQA dev gate build, queued).

## Next action
When part 3 finishes: score part-3 items (`python experiments/v2_steps/S3/scripts/s3.py run` then `report`), update S3/S4 reports, push. Meanwhile run the target-2 loop (CPU and agents).
