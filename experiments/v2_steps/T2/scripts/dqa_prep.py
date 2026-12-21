"""DetectiveQA (English) for target 2, idea F2: documents, questions, clue spans and the dev/test split.

Fixed before any build: 8 dev novels drawn with seed 0, one per length stratum (novels sorted by word count,
cut into 8 equal strata); every other novel is test. A question's gold = the clue paragraphs (clue_position >= 0);
the answer paragraph is never gold. The query is the question text only, without the options (decided before
any number exists: the options name the answer and are not part of a retrieval query).
Writes: $V2_CACHE/dqa/{documents_all.json, documents_dev.json, qa_all.json, qa_dev.json, paragraphs.json}
and results/v2_steps/T2/dqa_split.json (with sha256 of the question file)."""
import ast, glob, hashlib, json, random, re, sys
from pathlib import Path
from v2 import registry

ROOT = Path(glob.glob(str(Path(registry.os.environ.get("HF_HUB_CACHE", "/mnt/cache/taghavi/hub")) / "datasets--Phospheneser--DetectiveQA/snapshots/*/"))[0])
OUT = registry.CACHE / "dqa"; OUT.mkdir(parents=True, exist_ok=True)
MARK = re.compile(r"^\[(\d+)\] ?(.*)$")

def parse(path):
    paras, cur = {}, None
    for line in path.read_text(encoding="utf-8").split("\n"):
        m = MARK.match(line)
        if m:
            cur = int(m.group(1)); paras[cur] = m.group(2).strip()
        elif cur is not None and line.strip():
            paras[cur] += " " + line.strip()
    return paras

docs, para_map, words = {}, {}, {}
for f in sorted(ROOT.glob("novel_data_en/*.txt")):
    nid = f.name.split("-", 1)[0]
    p = parse(f); keys = sorted(p)
    docs[nid] = "\n".join(p[k] for k in keys)
    para_map[nid] = {str(k): p[k] for k in keys}
    words[nid] = len(docs[nid].split())

qa, bad = [], 0
for sub in ("human_anno", "AIsup_anno"):
    for f in sorted(ROOT.glob(f"anno_data_en/{sub}/*.json")):
        for b in json.loads(f.read_text()):
            nid = str(b["novel_id"])
            for i, q in enumerate(b["questions"]):
                cp = q["clue_position"]; cp = ast.literal_eval(cp) if isinstance(cp, str) else cp
                clues = sorted({int(c) for c in cp if int(c) >= 0 and str(int(c)) in para_map[nid] and len(para_map[nid][str(int(c))]) >= 20})
                if not clues:
                    bad += 1; continue
                qa.append({"id": f"{nid}_{sub[:2]}_{i:03d}", "question": q["question"].strip(), "document_id": nid, "annotation": sub.split("_")[0],
                           "answers": [q["options"][q["answer"]].strip()] if q["answer"] in q["options"] else [], "options_text": [v.strip() for v in q["options"].values()],
                           "retrieval_spans": [para_map[nid][str(c)] for c in clues], "clue_paragraphs": clues,
                           "answer_paragraph": int(q["answer_position"]) if str(q["answer_position"]).lstrip("-").isdigit() else -1})
# human and AI-supported files may repeat a question: keep the human one
seen, uniq = set(), []
for q in qa:
    k = (q["document_id"], q["question"].lower())
    if k not in seen:
        seen.add(k); uniq.append(q)
qa = uniq
order = sorted(docs, key=lambda n: (words[n], n)); rng = random.Random(0); k = len(order) // 8
dev = sorted(rng.choice(order[i * k:(i + 1) * k] if i < 7 else order[7 * k:]) for i in range(8))
for name, obj in (("documents_all.json", docs), ("documents_dev.json", {n: docs[n] for n in dev}), ("paragraphs.json", para_map),
                  ("qa_all.json", qa), ("qa_dev.json", [q for q in qa if q["document_id"] in dev])):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False))
sha = hashlib.sha256((OUT / "qa_all.json").read_bytes()).hexdigest()
split = {"seed": 0, "rule": "8 length strata, one random novel each (random.Random(0).choice per stratum)", "dev": dev, "test": sorted(set(docs) - set(dev)),
         "questions": {"dev": sum(q["document_id"] in dev for q in qa), "test": sum(q["document_id"] not in dev for q in qa), "dropped_no_clue": bad},
         "human_questions": {"dev": sum(q["document_id"] in dev and q["annotation"] == "human" for q in qa), "test": sum(q["document_id"] not in dev and q["annotation"] == "human" for q in qa)},
         "dev_words": {n: words[n] for n in dev}, "qa_all_sha256": sha, "query": "question text only, no options"}
(registry.RESULTS / "T2").mkdir(exist_ok=True)
(registry.RESULTS / "T2/dqa_split.json").write_text(json.dumps(split, indent=1))
print(json.dumps({k: v for k, v in split.items() if k != "test"}, indent=1))
