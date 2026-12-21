"""results/v2_steps/REPORT.md: the single file to follow the run on GitHub (replaces the Google Doc updates).

Assembled from the files every step already writes:
  1. Progress log   <- results/v2_steps/PROGRESS.md
  2. Results table  <- results/v2_steps/TABLE.md
  3. Step reports   <- results/v2_steps/S<n>_REPORT.md, in step order
Run after every step:  python -m v2.report_md
"""

from __future__ import annotations

import re
import time

from .registry import RESULTS

OUT = RESULTS / "REPORT.md"


def _body(path, drop_title: bool = True, levels: int = 1) -> str:
    text = path.read_text().strip()
    if drop_title:
        text = re.sub(r"\A# [^\n]*\n+", "", text)
    # demote headings by one level so the file keeps one H1
    return re.sub(r"(?m)^(#{1,5}) ", lambda m: "#" * levels + m.group(1) + " ", text)


def build() -> str:
    parts = [
        "# SAADI v2: run report",
        "",
        f"Updated {time.strftime('%d %b %Y, %H:%M')} (server time). Plan: the Google Doc \"SAADI V2\". "
        "This file replaces the plan document's \"Progress log\" and \"Results table\" sections during the run; "
        "it is rebuilt from the step files after every step.",
        "",
        "Contents: [Summary](#summary) · [Progress log](#progress-log) · [Results table](#results-table) · [Step reports](#step-reports)",
        "",
        "## Summary",
        "",
        _body(RESULTS / "SUMMARY.md", drop_title=True, levels=1) if (RESULTS / "SUMMARY.md").exists() else "(written at the end of the run)",
        "",
        "## Progress log",
        "",
        _body(RESULTS / "PROGRESS.md"),
        "",
        "## Results table",
        "",
        _body(RESULTS / "TABLE.md"),
        "",
        "## Step reports",
        "",
    ]
    reports = sorted(RESULTS.glob("S*_REPORT.md"), key=lambda p: int(re.match(r"S(\d+)", p.name).group(1)))
    reports += sorted(RESULTS.glob("T*_REPORT.md"), key=lambda p: int(re.match(r"T(\d+)", p.name).group(1)))  # target reports (new working mode)
    for p in reports:
        title = p.read_text().splitlines()[0].lstrip("# ").strip()
        parts += [f"### {title}", "", f"Source: [{p.name}]({p.name})", "", _body(p, drop_title=True, levels=2), ""]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    OUT.write_text(build())
    print(f"wrote {OUT}")
