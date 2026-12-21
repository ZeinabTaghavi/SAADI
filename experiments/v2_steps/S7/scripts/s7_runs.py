"""S7: RM3 rankings for all MuSiQue-32K questions (dev and test), by the same code as target 6 (t6_fusion.job),
saved as run files S7/musique_32k__{cr_rm3,s1_rm3,bm25_rm3}. Rankings only; no score is printed here."""
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "T6/scripts"))
import t6_fusion as T
from v2 import registry, metrics as M, runs

DS = "musique_32k"
qs = M.select(DS, "dev") + M.select(DS, "test"); by = defaultdict(list)
for q in qs: by[q["doc_id"]].append(q)
merged = defaultdict(dict)
with ProcessPoolExecutor(int(registry.os.environ.get("V2_WORKERS", "12"))) as ex:
    for o in ex.map(T.job, [(DS, d, l) for d, l in sorted(by.items())]):
        for m, r in o.items(): merged[m].update(r)
for m in ("cr_rm3", "s1_rm3", "bm25_rm3"):
    runs.save_run("S7", DS, m, merged[m], {"code": "t6_fusion.job (RM3 fb 10, 8 terms; lambda 0.5 text, 0.25 S1)"})
    print(m, len(merged[m]))
