"""Target 2 (F2, only if the dev gate passes): write the 54 DetectiveQA test novels and their questions from the files
dqa_prep.py made (split fixed in results/v2_steps/T2/dqa_split.json). Writes $V2_CACHE/dqa/{documents_test.json, qa_test.json}."""
import json
from v2 import registry
D = registry.CACHE / "dqa"
split = json.loads((registry.RESULTS / "T2/dqa_split.json").read_text())
docs = json.loads((D / "documents_all.json").read_text()); qa = json.loads((D / "qa_all.json").read_text())
dev = set(split["dev"]); test = sorted(n for n in docs if n not in dev)
(D / "documents_test.json").write_text(json.dumps({n: docs[n] for n in test}))
(D / "qa_test.json").write_text(json.dumps([q for q in qa if q["document_id"] in set(test)]))
print("test novels", len(test), "questions", sum(q["document_id"] in set(test) for q in qa))
