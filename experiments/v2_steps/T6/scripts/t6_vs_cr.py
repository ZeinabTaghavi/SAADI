"""Target 6 (no new setting, no new test print): every kept or reported v2 setting against Contextual Retrieval on the
test split, from the saved test runs. Paired bootstrap over documents and exact McNemar; Holm over the 3 datasets per setting."""
import json
import numpy as np
from v2 import registry, runs, metrics as M, evalx

CR = ("S0", "cr")
CANDS = {"S1": ("S1", "bm25f_live_item_idftext"), "S2b": ("S2b", "s2b_live"), "S1 + RM3": ("S2", "rm3_s1"), "T3 stack (not adopted)": ("T3", "stack_s2b"),
         "CR as a field (C_crfield)": ("S1", "cr_field"), "v1": ("S0", "v1_live")}
out = {}
for name, (step, m) in CANDS.items():
    out[name] = {}
    ps = []
    for ds in ("musique_32k", "qasper_64k", "novelhopqa", "loogle"):
        if not runs.exists(step, ds, m):
            continue
        qs = M.select(ds, "test")
        a = runs.load_run(step, ds, m)["rankings"]; b = runs.load_run(*CR[:1], ds, CR[1])["rankings"]
        ha = [float(evalx.hit(q, a[q["query_id"]], 10)) for q in qs]; hb = [float(evalx.hit(q, b[q["query_id"]], 10)) for q in qs]
        d = evalx.cluster_bootstrap_diff(ha, hb, [q["doc_id"] for q in qs])
        d["mcnemar"] = evalx.mcnemar_exact([x > 0 for x in ha], [x > 0 for x in hb]); d["hr"] = 100 * np.mean(ha); d["cr"] = 100 * np.mean(hb)
        out[name][ds] = d
    real = [ds for ds in ("musique_32k", "qasper_64k", "novelhopqa") if ds in out[name]]
    holm = evalx.holm({ds: out[name][ds]["p_two_sided"] for ds in real})
    for ds in real:
        out[name][ds]["holm"] = holm[ds]
    print(name, " | ".join(f"{ds}: {out[name][ds]['hr']:.1f} vs CR {out[name][ds]['cr']:.1f} {evalx.fmt_diff(out[name][ds])} McN p={out[name][ds]['mcnemar']['p']:.3f}" + (f" Holm {out[name][ds].get('holm'):.3f}" if 'holm' in out[name][ds] else "") for ds in out[name]), flush=True)
(registry.RESULTS / "T6" / "vs_cr_test.json").write_text(json.dumps(out, indent=1, default=float))
