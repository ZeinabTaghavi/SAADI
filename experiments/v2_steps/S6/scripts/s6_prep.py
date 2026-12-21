"""S6 inputs: the test documents of MuSiQue-32K and QASPER-64K (plus 2 dev documents each for the free check), as
the text the v1 states were chunked from (the v1 chunk texts joined by one space: the chunker joins sentence units
with one space, so this is the chunker's own normalized text). Writes $V2_CACHE/s6/<ds>/{documents_<part>.json, qa_<part>.json}."""
import json
from v2 import registry, splits, state

for ds in ("musique_32k", "qasper_64k"):
    parts = splits.doc_partition(ds)
    test = sorted(d for d, p in parts.items() if p == "test"); dev = sorted(d for d, p in parts.items() if p == "dev")[:2]
    qs = state.load_queries(ds)
    out = registry.CACHE / "s6" / ds; out.mkdir(parents=True, exist_ok=True)
    for part, ids in (("test", test), ("check", dev)):
        docs = state.load_documents(ds, ids)
        texts = {d: " ".join(c["text"].strip() for c in docs[d]["chunks"]) for d in ids}
        qa = [{"id": q["query_id"], "question": q["question"], "document_id": q["doc_id"], "answers": [], "retrieval_spans": []} for q in qs if q["doc_id"] in ids]
        (out / f"documents_{part}.json").write_text(json.dumps(texts, ensure_ascii=False))
        (out / f"qa_{part}.json").write_text(json.dumps(qa, ensure_ascii=False))
        print(ds, part, len(ids), "documents", sum(len(t.split()) for t in texts.values()), "words", len(qa), "questions", sum(len(docs[d]["chunks"]) for d in ids), "v1 chunks")
