"""S2: one hop through the memory at query time (no LLM, no rebuild).

1. Pivots: up to 3 records whose name or alias occurs in the query as a contiguous token
   sequence (dictionary match, longest first, titles stripped). A match in a description never
   makes a pivot. Forms made only of stopwords or tokens shorter than 3 characters are ignored.
2. Added names (at most 8, rarest first by chunk-text df):
   a. the pivot's other forms (name and aliases),
   b. names of other records that occur inside the pivot's descriptions,
   c. names of records whose descriptions contain one of the pivot's forms.
3. Every added name carries the step at which all record fields it rests on existed
   (`avail`), so the frozen view can give chunk c only the names available at its step.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .scorer import tokenize

TITLES = {"mr", "mrs", "miss", "ms", "dr", "doctor", "madame", "mme", "monsieur", "m", "sir", "lady", "lord", "captain", "capt",
          "colonel", "general", "major", "prince", "princes", "princess", "count", "countes", "baron", "baroness", "uncle", "aunt",
          "father", "mother", "brother", "sister", "master", "mistres", "professor", "prof", "rev", "reverend", "saint", "st", "king", "queen", "duke", "duches"}
STOP = set(("the a an of and or to in on at by for with from he she it they his her him them its their this that these those "
            "who whom what which one man woman boy girl old young little").split())
MAX_PIVOTS = 3
MAX_NAMES = 8
MAX_N = 6  # longest form, in tokens


def form_tokens(text: str) -> tuple[str, ...]:
    toks = tokenize(text)
    while toks and toks[0] in TITLES:
        toks = toks[1:]
    return tuple(toks)


def usable(ft: tuple[str, ...]) -> bool:
    return bool(ft) and len(ft) <= MAX_N and any(len(t) >= 3 and t not in STOP and t not in TITLES for t in ft)


@dataclass
class Graph:
    forms: dict  # token tuple -> list of (record, step)
    rec_forms: dict  # record -> list of (token tuple, step)
    mentions_out: dict  # record -> list of (other record, step): other's form in record's descriptions
    mentions_in: dict  # record -> list of (other record, step): record's form in other's descriptions
    reach: dict  # record -> number of linked chunks
    df: dict  # token -> chunk-text df


def build_graph(doc: dict) -> Graph:
    forms: dict = defaultdict(list)
    rec_forms: dict = defaultdict(list)
    for name, r in doc["records"].items():
        for text, step in [(name, r.get("name_step", -1)), *[(a, s) for a, s in r.get("aliases", [])]]:
            ft = form_tokens(text)
            if usable(ft):
                forms[ft].append((name, int(step)))
                rec_forms[name].append((ft, int(step)))
    mentions_out: dict = defaultdict(list)
    mentions_in: dict = defaultdict(list)
    for name, r in doc["records"].items():
        for d, dstep in r.get("descs", []):
            toks = tuple(tokenize(d))
            seen = set()
            for n in range(1, MAX_N + 1):
                for i in range(len(toks) - n + 1):
                    ft = toks[i : i + n]
                    for other, fstep in forms.get(ft, []):
                        if other == name or other in seen:
                            continue
                        seen.add(other)
                        st = max(int(dstep), fstep)
                        mentions_out[name].append((other, st))
                        mentions_in[other].append((name, st))
    reach: dict = defaultdict(int)
    for names in doc["links"].values():
        for n in names:
            reach[n] += 1
    df: dict = defaultdict(int)
    for c in doc["chunks"]:
        for t in set(tokenize(c["text"])):
            df[t] += 1
    return Graph(dict(forms), dict(rec_forms), dict(mentions_out), dict(mentions_in), dict(reach), dict(df))


def pivots(g: Graph, question: str) -> list[tuple[str, tuple[str, ...], int]]:
    """Longest-first, non-overlapping dictionary matches of record forms in the query."""
    q = tuple(tokenize(question))
    used = [False] * len(q)
    out: list = []
    for n in range(min(MAX_N, len(q)), 0, -1):
        for i in range(len(q) - n + 1):
            if any(used[i : i + n]):
                continue
            ft = q[i : i + n]
            cands = g.forms.get(ft)
            if not cands:
                continue
            # one form may name several records: most linked first
            for rec, step in sorted(cands, key=lambda rs: (-g.reach.get(rs[0], 0), rs[1])):
                if rec not in [p[0] for p in out]:
                    out.append((rec, ft, step))
                    break
            for j in range(i, i + n):
                used[j] = True
            if len(out) >= MAX_PIVOTS:
                return out
    return out


def expansions(g: Graph, question: str, *, max_names: int = MAX_NAMES, max_reach: int | None = None, kinds: tuple[str, ...] | None = None, pivot_ok=None) -> list[dict]:
    """Added names: [{tokens, avail, kind, pivot, record}] rarest first, at most max_names.
    S2b gates (defaults = S2): only pivots whose record links to at most max_reach chunks; only the given kinds."""
    qset = set(tokenize(question))
    cands: dict[tuple, dict] = {}

    def add(ft, avail, kind, pivot, rec):
        if kinds is not None and kind not in kinds:
            return
        if not usable(ft) or set(ft) <= qset:
            return
        prev = cands.get(ft)
        if prev is None or avail < prev["avail"]:
            cands[ft] = {"tokens": ft, "avail": int(avail), "kind": kind, "pivot": pivot, "record": rec}

    for prec, pform, pstep in pivots(g, question):
        if max_reach is not None and g.reach.get(prec, 0) > max_reach:
            continue
        if pivot_ok is not None and not pivot_ok(prec, pform):  # G-hop gate (target 3)
            continue
        for ft, st in g.rec_forms.get(prec, []):
            add(ft, max(pstep, st), "alias_of_pivot", prec, prec)
        for other, st in g.mentions_out.get(prec, []):
            for ft, fst in g.rec_forms.get(other, []):
                add(ft, max(pstep, st, fst), "named_in_pivot_desc", prec, other)
        for other, st in g.mentions_in.get(prec, []):
            for ft, fst in g.rec_forms.get(other, []):
                add(ft, max(pstep, st, fst), "desc_names_pivot", prec, other)

    def rarity(c):
        new = [t for t in c["tokens"] if t not in qset]
        return min((g.df.get(t, 0) for t in new), default=10**9)

    return sorted(cands.values(), key=lambda c: (rarity(c), c["avail"], c["tokens"]))[:max_names]


def expanded_terms(question: str, exps: list[dict], lam: float) -> tuple[dict[str, float], dict[str, int]]:
    """Query term weights (original counts, added tokens at lam) and per added token its availability step."""
    from collections import Counter

    qt = {t: float(n) for t, n in Counter(tokenize(question)).items()}
    avail: dict[str, int] = {}
    for e in exps:
        for t in e["tokens"]:
            if t in qt and t not in avail:
                continue
            qt.setdefault(t, lam)
            avail[t] = min(avail.get(t, 10**9), e["avail"])
    return qt, avail
