#!/usr/bin/env python3
"""S4: the decision numbers after S1 to S3 (green / yellow / red), from runs already computed once.

Primary setting (plan, S4): BM25, S1 scoring with dev weights, S2 on = S2 method s2_s1_hop_live;
its frozen twin at the same lambda = s2_s1_hop_frozen_lw. Nothing is tuned here.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from v2 import evalx, metrics as M, registry
from v2.registry import RESULTS

OUT = RESULTS / "S4"
LIVE = ("S2", "s2_s1_hop_live")
FROZEN = ("S2", "s2_s1_hop_frozen_lw")
MAIN = ("musique_32k", "qasper_64k", "novelhopqa")


def main() -> int:
    global LIVE, FROZEN, OUT
    if len(sys.argv) > 1 and sys.argv[1] == "--s2b":
        LIVE, FROZEN = ("S2b", "s2b_live"), ("S2b", "s2b_frozen")
        OUT = RESULTS / "S4" / "s2b"
    df = pd.read_parquet(registry.E2B_PER_QUERY)
    bridge = {ds: frozenset(df[(df.dataset == ds) & df.bridge_query].query_id.astype(str)) for ds in MAIN}
    res: dict = {"primary": {"live": LIVE, "frozen": FROZEN}, "green": {}, "yellow": {}}
    for ds in MAIN:
        qb = M.select(ds, "test", ids=bridge[ds])
        qa = M.select(ds, "test")
        res["green"][ds] = {"bridge_n": len(qb), "bridge": M.compare(LIVE, FROZEN, ds, qb), "all_n": len(qa), "all": M.compare(LIVE, FROZEN, ds, qa)}
    # Holm over the three bridge-list tests (two-sided bootstrap p, documents resampled)
    res["green"]["holm"] = evalx.holm({ds: res["green"][ds]["bridge"]["p_two_sided"] for ds in MAIN})
    green_hits = [ds for ds in MAIN if res["green"][ds]["bridge"]["diff"] >= 1.0 and res["green"][ds]["bridge"]["lo"] > 0 and res["green"]["holm"][ds] < 0.05]
    no_harm = all(res["green"][ds]["all"]["diff"] >= -0.3 for ds in MAIN)
    res["green"]["pass"] = bool(green_hits) and no_harm
    res["green"]["datasets_passing"] = green_hits
    res["green"]["no_harm_all_queries"] = no_harm

    q13 = M.select("probe_p1b", "all", cells=(1, 2, 3))
    q5 = M.select("probe_p1b", "all", cells=(5,))
    live = M.summary(*LIVE[:1], "probe_p1b", LIVE[1], q13)["hr10"]
    lf = M.compare(LIVE, FROZEN, "probe_p1b", q13)
    vr = M.compare(LIVE, ("S2", "rm3_text"), "probe_p1b", q13)
    c5 = sum(M.hits(LIVE[0], "probe_p1b", LIVE[1], q5))
    res["yellow"] = {"live_hr10_cells_1_3": live, "live_minus_frozen": lf, "primary_minus_bm25_rm3": vr, "cell5_hits": c5, "cell5_n": len(q5),
                     "checks": {"live >= 15%": live >= 15, "live - frozen >= +10": lf["diff"] >= 10, "primary - RM3 >= +8, McNemar p < 0.05": vr["diff"] >= 8 and vr["mcnemar"]["p"] < 0.05, "cell 5 <= 1 hit": c5 <= 1}}
    res["yellow"]["pass"] = all(res["yellow"]["checks"].values())
    res["result"] = "green" if res["green"]["pass"] else ("yellow" if res["yellow"]["pass"] else "red")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decision_numbers.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
