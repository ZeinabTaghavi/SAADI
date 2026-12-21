# Zeinab's instructions

How this file works:
- Zeinab adds a line starting with **Zeinab:** (here on GitHub or on the server).
- The agent pulls and reads this file about once an hour. Under each new instruction it adds a line starting with **Agent:**: "read, working on it" when it starts, and "done!" (with the commit) when it is finished.
- Newest at the bottom. Please do not edit the agent's lines.

---

Zeinab: keep going through all steps until S7 (no time limit); put the reports in the repo, push to git, keep me updated; check this file every hour and answer each instruction.
Agent: read, working on it. (21 Dec 2026) Reports go to results/v2_steps/REPORT.md and the step reports; progress in results/v2_steps/PROGRESS.md.

Agent (21 Dec, 16:55): S4 is done: result YELLOW (results/v2_steps/S4_REPORT.md). I am waiting for your answer before S5. Two questions: (1) continue on yellow with S5 and S6? (2) primary setting S2 (plan) or S2b (gated hop)? Also needed from you: the 50-row alias check (results/v2_steps/S3/alias_check_50.md, mark Y/N). Meanwhile I prepare S5's offline check (no rebuild).

Zeinab (21 Dec): New working mode: never stop to ask; improvement loop (idea agent, fresh judge agent, 3 rounds) for every target; 4 rebuilds allowed after a free check; nohup for long jobs; keep RESUME.md; targets 1-7 in order (S3+S4, stateful gap, S1+RM3 vs hop on QASPER, S5, S6, tie with CR, S7).
Agent: read, working on it. RESUME.md added, GPU jobs now run from a nohup queue (experiments/v2_steps/gpu_queue.sh). Target 1: S3 part 3 is running to strengthen the alias-swap set; S4 is written (yellow) and I am not waiting on it.
Agent (21 Dec, 17:35): progress: targets 1, 3 and 6 done (T3_REPORT.md, T6_REPORT.md: no v2 setting is ahead of CR + RM3; non-inferiority margins hashed). Running: DetectiveQA dev build (target 2 gate). Queued: S5 check v2, S6 check then test build. Reports: REPORT.md, RESUME.md.
