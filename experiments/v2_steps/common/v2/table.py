"""results/v2_steps/TABLE.md, rendered from results/v2_steps/table_rows.json.

Each row: step, change, kind ('step' | 'control' | 'reference'), cells per column, decision.
A cell is {"value": float|str, "diff": {"diff","lo","hi"}|None, "ref": "<row id it is compared with>"}.
Steps write their rows with upsert_row(); the file is re-rendered every time.
"""

from __future__ import annotations

import json

from .registry import RESULTS

COLUMNS = [
    ("musique_32k", "MuSiQue-32K"),
    ("qasper_64k", "QASPER-64K"),
    ("novelhopqa", "NovelHopQA"),
    ("alias_swap", "Alias-swap"),
    ("probe", "Probe (cells 1-3)"),
    ("live_minus_frozen", "Live minus frozen"),
    ("calls", "Calls per chunk"),
]
ROWS = RESULTS / "table_rows.json"
TABLE = RESULTS / "TABLE.md"

HEADER = """# SAADI v2: results table

Main deliverable of the v2 step run (plan: "Results table"). BM25, **test split**, HR@10 in %
(strict rule of the paper). Each cell: value, then in brackets the difference from the row named
in "vs" with its 95% interval (paired bootstrap, 10,000 resamples, seed 42; documents resampled on
real data, personas on the probe). **Bold**: the interval excludes zero. Probe = bridge probe,
cells 1-3, 90 personas (development set for the memory; never used to choose a setting).
Live minus frozen: same scoring with final records against records as of each chunk's step, on the
test split, per dataset (M = MuSiQue-32K, Q = QASPER-64K, N = NovelHopQA).
Rendered from table_rows.json by experiments/v2_steps/common/v2/table.py; do not edit by hand.
"""


def load_rows() -> list[dict]:
    return json.loads(ROWS.read_text()) if ROWS.exists() else []


def upsert_row(row: dict) -> None:
    rows = load_rows()
    old = next((r for r in rows if r["id"] == row["id"]), None)
    if old is not None and not row.get("sentence") and old.get("sentence"):
        row["sentence"] = old["sentence"]  # hand-written sentences survive a rerun
    rows = [r for r in rows if r["id"] != row["id"]]
    rows.append(row)
    rows.sort(key=lambda r: r.get("order", 999))
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    ROWS.write_text(json.dumps(rows, indent=1))
    render()


def cell_text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    v = c.get("value")
    s = f"{v:.1f}" if isinstance(v, (int, float)) else str(v or "")
    d = c.get("diff")
    if d:
        t = f"{d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"
        if d["lo"] > 0 or d["hi"] < 0:
            t = f"**{t}**"
        s += f" ({t})"
    return s


def render() -> None:
    rows = load_rows()
    lines = [HEADER, "", "| Step | Change | vs | " + " | ".join(h for _, h in COLUMNS) + " | Decision |", "|" + "---|" * (len(COLUMNS) + 4)]
    for r in rows:
        cells = [cell_text(r["cells"].get(k)) for k, _ in COLUMNS]
        lines.append(f"| {r['step']} | {r['change']} | {r.get('vs', '')} | " + " | ".join(cells) + f" | {r.get('decision', '')} |")
    lines.append("")
    lines.append("## One sentence per step")
    lines.append("")
    for r in rows:
        if r.get("sentence"):
            lines.append(f"- **{r['step']}, {r['change']}.** {r['sentence']}")
    notes = [r for r in rows if r.get("note")]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {r['step']} {r['change']}: {r['note']}" for r in notes]
    TABLE.write_text("\n".join(lines) + "\n")
