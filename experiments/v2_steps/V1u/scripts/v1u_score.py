"""V1u scoring (rule: results/v2_steps/V1u/primary_V1u.json): S1 live, S1 frozen, S2b, S1 + RM3 on state v1u_<ds>
against the same code on the v1 state (S6/scripts/s6_score.score). --part dev: keep rule; --part test: printed once,
only if the dev keep rule held."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S6/scripts")); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "S2/scripts"))
import s6_score
from v2 import registry, evalx, runs, metrics as M

DATASETS = ("musique_32k", "qasper_64k", "novelhopqa", "loogle")

def job(args):
    st, qs = args; keep = {}
    return s6_score.score(st, qs, keep), keep

def scored(st, qs, W, rankings=None):
    by = {}
    for q in qs: by.setdefault(q["doc_id"], []).append(q)
    out = {}
    with ProcessPoolExecutor(W) as ex:
        for r, kp in ex.map(job, [(st, l) for _, l in sorted(by.items())]):
            for k, v in r.items(): out.setdefault(k, {}).update(v)
            if rankings is not None:
                for k, v in kp.items(): rankings.setdefault(k, {}).update(v)
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="dev", choices=["dev", "test"]); a = ap.parse_args()
    W = int(registry.os.environ.get("V2_WORKERS", "12"))
    if a.part == "test":
        dv = json.loads((registry.RESULTS / "V1u/scores_dev.json").read_text()); assert dv["keep"], "keep rule failed on dev: no test print"
    res = {}
    for ds in DATASETS:
        qs = M.select(ds, a.part); ids = [q["query_id"] for q in qs]; dd = [q["doc_id"] for q in qs]
        rk = {}; u = scored(f"v1u_{ds}", qs, W, rk); b = scored(ds, qs, W)
        r = {"n": len(qs)}
        for k in u:
            x = [u[k][i] for i in ids]; y = [b[k][i] for i in ids]
            r[k] = {"v1u": 100 * np.mean(x), "v1": 100 * np.mean(y), "diff": evalx.cluster_bootstrap_diff(x, y, dd)}
        for tag, S in (("v1u", u), ("v1", b)):
            r[f"live_minus_frozen_{tag}"] = evalx.cluster_bootstrap_diff([S["s1_live"][i] for i in ids], [S["s1_frozen"][i] for i in ids], dd)
        res[ds] = r
        print(ds, a.part, {k: (round(v["v1u"], 1), round(v["v1"], 1), evalx.fmt_diff(v["diff"])) for k, v in r.items() if isinstance(v, dict) and "v1u" in v},
              "| live-frozen v1u", evalx.fmt_diff(r["live_minus_frozen_v1u"]), "v1", evalx.fmt_diff(r["live_minus_frozen_v1"]), flush=True)
        if a.part == "test":
            for k, v in rk.items(): runs.save_run("V1u", ds, "v1u_" + k, v, {"state": f"v1u_{ds}", "settings": "primary_V1u.json"})
    if a.part == "dev":
        d = [res[ds]["s1_live"]["diff"]["diff"] for ds in DATASETS]
        res["keep"] = bool(sum(x > 0 for x in d) >= 2 and min(d) >= -0.5); print("KEEP" if res["keep"] else "NOT KEPT", [round(x, 2) for x in d])
    (registry.RESULTS / "V1u" / f"scores_{a.part}.json").write_text(json.dumps(res, indent=1, default=float))

if __name__ == "__main__":
    main()
