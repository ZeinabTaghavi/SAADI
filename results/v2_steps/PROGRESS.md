# Progress log (copy of the "Progress log" table in the plan document)

| Date and time | Step | Status | What was done and what was found | Next |
|---|---|---|---|---|
| 18 Dec 2026 | Plan | Written | The plan and the agent prompt were written. No experiment has run yet. | Input check, then S0. |
| 18 Dec 2026, 22:30 | Inputs + S0 | Done | All inputs found (v1 states x4, probe states run 0 and 1b, 3,184 of 3,184 run 1b raw replies, CR contexts x4, E2b list). Study venv was gone: rebuilt in /mnt/cache/taghavi/saadi_v2/venv. S0: v1 reproduces the paper hit for hit on all 4 datasets; test split v1 HR@10 M 78.4, Q 27.4, N 21.2; live minus frozen 0 everywhere; probe cells 1-3: v1 3.3%, p1b 5.6%. | S1: per-word field scoring (BM25F), dev grid, primary.json before any test number. |
| 18 Dec 2026, 22:45 | Reporting | Changed | The Google Doc cannot be written from the server (no signed-in account). By Zeinab's decision, results/v2_steps/REPORT.md on GitHub replaces the doc's "Progress log" and "Results table" from now on; it is rebuilt after every step. Open points sent to Zeinab: LooGLE state is 500-token (plan says 100); NovelHopQA has queries for 16 of 18 books (dev 7, test 9); GPUs now 0-3 only, so S5 and S6 run one after the other. | S1. |
