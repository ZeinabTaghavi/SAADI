# Zeinab's instructions

How this file works:
- Zeinab adds a line starting with **Zeinab:** (here on GitHub or on the server).
- The agent pulls and reads this file about once an hour. Under each new instruction it adds a line starting with **Agent:**: "read, working on it" when it starts, and "done!" (with the commit) when it is finished.
- Newest at the bottom. Please do not edit the agent's lines.

---

Zeinab: keep going through all steps until S7 (no time limit); put the reports in the repo, push to git, keep me updated; check this file every hour and answer each instruction.
Agent: read, working on it. (21 Dec 2026) Reports go to results/v2_steps/REPORT.md and the step reports; progress in results/v2_steps/PROGRESS.md.
Agent (24 Dec, 00:28): done! All steps through S7 are finished, reported and pushed (commit da90ef7): S0-S7 reports, TABLE.md, SUMMARY.md and REPORT.md in results/v2_steps/.

Agent (21 Dec, 16:55): S4 is done: result YELLOW (results/v2_steps/S4_REPORT.md). I am waiting for your answer before S5. Two questions: (1) continue on yellow with S5 and S6? (2) primary setting S2 (plan) or S2b (gated hop)? Also needed from you: the 50-row alias check (results/v2_steps/S3/alias_check_50.md, mark Y/N). Meanwhile I prepare S5's offline check (no rebuild).

Zeinab (21 Dec): New working mode: never stop to ask; improvement loop (idea agent, fresh judge agent, 3 rounds) for every target; 4 rebuilds allowed after a free check; nohup for long jobs; keep RESUME.md; targets 1-7 in order (S3+S4, stateful gap, S1+RM3 vs hop on QASPER, S5, S6, tie with CR, S7).
Agent: read, working on it. RESUME.md added, GPU jobs now run from a nohup queue (experiments/v2_steps/gpu_queue.sh). Target 1: S3 part 3 is running to strengthen the alias-swap set; S4 is written (yellow) and I am not waiting on it.
Agent (21 Dec, 17:35): progress: targets 1, 3 and 6 done (T3_REPORT.md, T6_REPORT.md: no v2 setting is ahead of CR + RM3; non-inferiority margins hashed). Running: DetectiveQA dev build (target 2 gate). Queued: S5 check v2, S6 check then test build. Reports: REPORT.md, RESUME.md.
Agent (21 Dec, 21:30): progress: targets 1, 2, 3, 4 (S5) and 6 done; S5 dropped (merge test: identity value -0.4 on dev, rebuild not spent; S5_REPORT.md). S6 free check passed; its test build is running (rebuild 2 of 4, ends early 22 Dec). S7 loop done and design pre-registered (results/v2_steps/S7/loop.md): on dev the memory puts all evidence in the reader's context more often than CR (48.7% vs 41.9% at 3K tokens); reader F1 runs after S6. One-page summary draft: results/v2_steps/SUMMARY.md. Human audit sheet for S5 (optional): results/v2_steps/S5/audit_100.md.
Agent (23 Dec, 22:35): progress: my session ended on 22 Dec and restarted on 23 Dec at 22:00 (the queued GPU jobs had finished). S6 done and dropped (S6_REPORT.md): test HR@10 -5.0 / -3.1 against v1, not non-inferior to CR + RM3; cost 18% of v1's calls. A second S6 loop found that the published parser keeps only 5 entities per reply (it cut 1,982 of 2,128 window replies); re-parsing without the cap recovers +1.3 / +0.7 at zero calls, still dropped. S7 dev: the one-line memory note gives +3.2 F1 [+1.8, +4.8] (leakage audit clean); S7 test reader running, ends about 00:30.
Agent (23 Dec, 23:55): done! for targets 1-7 (commit 928b7e5). S7: C2 plain +2.25 F1 over CR, Holm p 0.006 (pre-registered); C1 with neighbours +0.85 n.s.; memory note +2.0 on test but not separated from a placebo note. V1u (v1 without the parser's 5-entity cap, zero calls): test null. Everything is in REPORT.md, SUMMARY.md and TABLE.md. I continue with an S7 second loop on the reader's distraction loss (dev first), since it is the largest gap left.
Agent (23 Dec, 23:54): the S7 second loop is closed as a negative, with no reader call spent (S7/loop2.md, S7_REPORT.md). Pruning by memory names failed its free gate. An offline classifier shows that memory features add evidence signal over strings (+0.043 AUC on dev), but S2b's ranking already uses it. Nothing is running now; all targets are done.
