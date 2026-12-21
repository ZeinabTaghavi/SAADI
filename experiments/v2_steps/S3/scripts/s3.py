#!/usr/bin/env python3
"""S3: alias-swap queries, a real-text test of the memory (no rebuild).

Subcommands
  verify   parse the raw LLM replies, check every quote by string match in the book, write the alias table
           and a 50-row sheet for Zeinab's hand check (results/v2_steps/S3/)
  build    swap the name in real NovelHopQA questions on the probe books (code only); keep an item only if
           the new form is absent from every gold chunk; place the link before / after the gold chunks
  run      every method on the original and the swapped question (settings from the hashed primary files;
           the alias-swap queries never choose a setting)
  report   drops per method, by link position; table rows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v2 import evalx, registry, runs, state
from v2.hop import STOP, TITLES
from v2.registry import RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine_aliases import BOOK_DIR, BOOKS  # noqa: E402

STEP = "S3"
OUT = RESULTS / "S3"
CACHE = registry.CACHE / "S3"
WORKERS = int(os.environ.get("V2_WORKERS", "10"))
PRONOUNS = set("i me my he him his she her hers they them their it its we us our you your who whom".split())
GENERIC = set("man woman boy girl child lady gentleman father mother son daughter husband wife friend stranger master mistress servant old young little".split())


def log(msg: str) -> None:
    print(f"[S3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- text normalisation for quote checks ----------

def fold(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\x9c", '"').replace("\x9d", '"')
    return s


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(s).lower())


def strict_norm(s: str) -> str:
    return re.sub(r"\s+", " ", fold(s)).strip()


def find_seq(hay: list[str], needle: list[str], start: int = 0) -> int:
    if not needle:
        return -1
    n = len(needle)
    first = needle[0]
    i = start
    while True:
        try:
            i = hay.index(first, i)
        except ValueError:
            return -1
        if hay[i : i + n] == needle:
            return i
        i += 1


def core(form: str) -> list[str]:
    """Form words without leading titles and articles."""
    w = words(form)
    while w and (w[0] in TITLES or w[0] in ("the", "a", "an", "old", "young", "little")):
        w = w[1:]
    return w


def content(form: str) -> set[str]:
    return {t for t in words(form) if t not in STOP and t not in TITLES and t not in PRONOUNS}


# ---------- verify ----------

def parse_reply(text: str) -> list[dict]:
    t = text.split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    a, b = t.find("["), t.rfind("]")
    if a < 0 or b < a:
        return []
    try:
        v = json.loads(t[a : b + 1])
    except json.JSONDecodeError:
        return []
    return [x for x in v if isinstance(x, dict)]


def cmd_verify(_a) -> int:
    raw = [json.loads(l) for f in ("alias_raw.jsonl", "alias_raw_pass2.jsonl") if (CACHE / f).exists() for l in (CACHE / f).open()]
    books = {b: (BOOK_DIR / b / "original.txt").read_text(encoding="utf-8") for b in BOOKS}
    bw = {b: words(t) for b, t in books.items()}
    bs = {b: strict_norm(t) for b, t in books.items()}
    checks: Counter = Counter()
    pairs: dict = {}
    n_items = 0
    for r in raw:
        items = parse_reply(r["text"])
        checks["replies_parsed" if items or r["text"].strip().endswith("[]") else "replies_unparsed"] += 1
        for it in items:
            n_items += 1
            fa, fb = str(it.get("form_a", "")).strip(), str(it.get("form_b", "")).strip()
            b = r["book"]
            row = {"book": b, "character": str(it.get("character", "")).strip(), "form_a": fa, "form_b": fb, "kind": str(it.get("kind", "")),
                   "quote_a": str(it.get("quote_a", "")), "quote_b": str(it.get("quote_b", "")), "link_quote": str(it.get("link_quote", "")), "window": r["window"]}
            why = []
            ca, cb = content(fa), content(fb)
            if not core(fa) or not core(fb) or not ca or not cb:
                why.append("form_without_content_word")
            elif ca & cb:
                why.append("forms_share_a_word")
            elif set(core(fa)) <= GENERIC | STOP or set(core(fb)) <= GENERIC | STOP:
                why.append("generic_form")
            for q, f, tag in ((row["quote_a"], fa, "quote_a"), (row["quote_b"], fb, "quote_b"), (row["link_quote"], None, "link_quote")):
                qw = words(q)
                pos = find_seq(bw[b], qw)
                row[f"{tag}_strict"] = strict_norm(q) in bs[b] if q else False
                row[f"{tag}_pos"] = pos
                if pos < 0:
                    why.append(f"{tag}_not_in_book")
                elif f is not None and find_seq(qw, core(f)) < 0:
                    why.append(f"{tag}_lacks_form")
            lw = words(row["link_quote"])
            row["link_has_a"] = find_seq(lw, core(fa)) >= 0
            row["link_has_b"] = find_seq(lw, core(fb)) >= 0
            if not (row["link_has_a"] and row["link_has_b"]):
                why.append("link_quote_lacks_a_form")
            row["checks_failed"] = why
            key = (b, frozenset([" ".join(core(fa)), " ".join(core(fb))]))
            row["key"] = f"{b}|" + "|".join(sorted(key[1]))
            prev = pairs.get(key)
            if prev is None or (not why and prev["checks_failed"]) or (bool(why) == bool(prev["checks_failed"]) and row["link_quote_pos"] >= 0 and (prev["link_quote_pos"] < 0 or row["link_quote_pos"] < prev["link_quote_pos"])):
                if prev is not None:
                    row["n_mentions"] = prev.get("n_mentions", 1) + 1
                pairs[key] = row
            else:
                prev["n_mentions"] = prev.get("n_mentions", 1) + 1
            for w in why:
                checks[w] += 1
    rows = list(pairs.values())
    # a form that names two different characters in one book is ambiguous
    owner = defaultdict(set)
    for r in rows:
        if not r["checks_failed"]:
            for f in (r["form_a"], r["form_b"]):
                owner[(r["book"], " ".join(core(f)))].add(" ".join(core(r["character"])) or r["character"].lower())
    for r in rows:
        if not r["checks_failed"] and any(len(owner[(r["book"], " ".join(core(f)))]) > 1 for f in (r["form_a"], r["form_b"])):
            r["checks_failed"].append("form_names_two_characters")
            checks["form_names_two_characters"] += 1
    ok = [r for r in rows if not r["checks_failed"]]
    for i, r in enumerate(sorted(ok, key=lambda r: (r["book"], r["key"]))):
        r["pair_id"] = f"{r['book']}-{i:03d}"
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "alias_table.jsonl").open("w") as f:
        for r in sorted(rows, key=lambda r: (bool(r["checks_failed"]), r["book"], r["key"])):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    stats = {"replies": len(raw), "items": n_items, "unique_pairs": len(rows), "verified_pairs": len(ok), "per_book": dict(Counter(r["book"] for r in ok)),
             "kinds": dict(Counter(r["kind"] for r in ok)), "failed_checks": dict(checks), "strict_match_all_three": sum(r["quote_a_strict"] and r["quote_b_strict"] and r["link_quote_strict"] for r in ok)}
    (OUT / "alias_stats.json").write_text(json.dumps(stats, indent=1))
    # 50 rows for the hand check (seeded sample; all if fewer)
    rng = random.Random(registry.SEED)
    sample = sorted(rng.sample(ok, min(50, len(ok))), key=lambda r: r["pair_id"])
    md = ["# S3 alias table: 50 rows for the hand check", "",
          "Mark each row in the last column: **Y** (the two forms name the same individual in this book) or **N** (they do not), optionally with a note. "
          "Every quote below was found in the book by code (word sequence match; `strict` = exact text match after whitespace normalisation).", "",
          "| # | pair | book | form A | form B | kind | link quote | strict | Y / N |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(sample, 1):
        lq = r["link_quote"].replace("|", "/").replace("\n", " ")
        md.append(f"| {i} | {r['pair_id']} | {BOOKS[r['book']]} | {r['form_a']} | {r['form_b']} | {r['kind']} | {lq} | {'yes' if r['link_quote_strict'] else 'no'} |  |")
    (OUT / "alias_check_50.md").write_text("\n".join(md) + "\n")
    log(json.dumps(stats))
    return 0


# ---------- build ----------

def chunk_index(cid: str) -> int:
    return int(cid.rsplit(":", 1)[1])


def gold_chunks(q: dict) -> set[str]:
    out = set(q.get("gold") or [])
    for g in q.get("groups") or []:
        out |= set(g if isinstance(g, list) else [])
    return out


def form_regex(form_words: list[str]) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + r"[^A-Za-z0-9]+".join(re.escape(w) for w in form_words) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def cmd_build(_a) -> int:
    pairs = [json.loads(l) for l in (OUT / "alias_table.jsonl").open()]
    pairs = [p for p in pairs if not p["checks_failed"]]
    qs = [q for q in state.load_queries("novelhopqa") if q["doc_id"] in BOOKS and evalx.eligible(q)]
    docs = state.load_documents("novelhopqa", sorted({q["doc_id"] for q in qs}))
    chunk_words = {d: {c["id"]: words(c["text"]) for c in doc["chunks"]} for d, doc in docs.items()}
    # stream of words with chunk index, to place a link quote
    streams = {}
    for d, doc in docs.items():
        ws, ci = [], []
        for c in doc["chunks"]:
            w = words(c["text"])
            ws += w
            ci += [chunk_index(c["id"])] * len(w)
        streams[d] = (ws, ci)
    groups_resolved = {}
    items, reasons = [], Counter()
    for q in qs:
        golds = q.get("gold") or []
        gchunks = set(golds)
        for g in q.get("groups") or []:
            gchunks |= set(map(str, g)) if isinstance(g, list) else set()
        groups_resolved[q["query_id"]] = gchunks
        for p in [p for p in pairs if p["book"] == q["doc_id"]]:
            for src, dst in ((p["form_a"], p["form_b"]), (p["form_b"], p["form_a"])):
                cs, cd = core(src), core(dst)
                m = form_regex(words(src)).search(q["question"]) or form_regex(cs).search(q["question"])
                if not m:
                    continue
                reasons["candidate"] += 1
                if find_seq(words(q["question"]), cd) >= 0:
                    reasons["new_form_already_in_question"] += 1
                    continue
                gold_ids = _gold_ids(q, docs[q["doc_id"]])
                if any(find_seq(chunk_words[q["doc_id"]][g], cd) >= 0 for g in gold_ids):
                    reasons["new_form_in_a_gold_chunk"] += 1
                    continue
                new_text = dst
                if m.group(0)[:1].isupper() and new_text[:1].islower():
                    new_text = new_text  # keep the form as written in the book (e.g. "the master of Thornfield")
                swapped = q["question"][: m.start()] + new_text + q["question"][m.end() :]
                ws, ci = streams[q["doc_id"]]
                lp = find_seq(ws, words(p["link_quote"]))
                link_chunk = ci[lp] if lp >= 0 else None
                gi = sorted(chunk_index(g) for g in gold_ids)
                if link_chunk is None:
                    where = "unknown"
                elif link_chunk < gi[0]:
                    where = "before"
                elif link_chunk > gi[-1]:
                    where = "after"
                else:
                    where = "inside"
                # earliest chunk that holds both forms (any statement of the link the book makes, not only the quoted one)
                both = [chunk_index(c) for c, w in chunk_words[q["doc_id"]].items() if find_seq(w, cs) >= 0 and find_seq(w, cd) >= 0]
                first_both = min(both) if both else None
                items.append({
                    "item_id": hashlib.sha1(f"{q['query_id']}|{p['pair_id']}|{src}".encode()).hexdigest()[:12],
                    "query_id": q["query_id"], "doc_id": q["doc_id"], "pair_id": p["pair_id"], "kind": p["kind"],
                    "from_form": src, "to_form": dst, "matched": m.group(0), "original": q["question"], "swapped": swapped,
                    "gold": q.get("gold"), "groups": q.get("groups"), "gold_chunk_idx": gi,
                    "link_chunk": link_chunk, "link_position": where, "first_cooccurrence_chunk": first_both,
                    "cooccurrence_before_gold": first_both is not None and first_both < gi[0],
                })
                reasons["kept"] += 1
    seen, uniq = set(), []
    for it in items:
        k = (it["query_id"], it["swapped"])
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    with (OUT / "alias_swap_items.jsonl").open("w") as f:
        for it in uniq:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {"queries_on_probe_books": len(qs), "pairs_used": len({i["pair_id"] for i in uniq}), "items": len(uniq), "reasons": dict(reasons),
             "link_position": dict(Counter(i["link_position"] for i in uniq)), "per_book": dict(Counter(i["doc_id"] for i in uniq)),
             "distinct_questions": len({i["query_id"] for i in uniq}), "kinds": dict(Counter(i["kind"] for i in uniq))}
    (OUT / "items_stats.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps(stats))
    if len(uniq) < 100:
        log("fewer than 100 pairs: part 3 (LLM-written questions from gold sentences) is needed")
    return 0


def _gold_ids(q: dict, doc: dict) -> list[str]:
    """Chunk ids of every gold chunk and every chunk of every evidence group."""
    ids = list(q.get("gold") or [])
    for g in q.get("groups") or []:
        if isinstance(g, list):
            ids += [str(x) for x in g]
    if not ids:
        raise ValueError(f"no gold for {q['query_id']}")
    return sorted(set(ids), key=chunk_index)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    sub.add_parser("build")
    sub.add_parser("run")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd in ("run", "report"):
        from s3_run import main as rm

        return rm(a.cmd)
    return {"verify": cmd_verify, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
