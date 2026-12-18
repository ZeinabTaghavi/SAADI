"""Run files: one gzipped JSON per (step, state, method) under /mnt/cache/taghavi/saadi_v2/runs/<step>/.

A run holds, per query, the ranked chunk ids to depth 200. Every number in the
tables is computed from run files plus the query lists and the split files, so a
table cell can always be traced to one run file.
"""

from __future__ import annotations

import gzip
import io
import hashlib
import json
from pathlib import Path

from .registry import runs_dir


def run_path(step: str, state: str, method: str) -> Path:
    return runs_dir(step) / f"{state}__{method}.json.gz"


def save_run(step: str, state: str, method: str, rows: dict[str, list[str]], meta: dict | None = None) -> Path:
    path = run_path(step, state, method)
    tmp = path.with_suffix(".tmp")
    with gzip.GzipFile(tmp, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8") as h:
        json.dump({"step": step, "state": state, "method": method, "meta": meta or {}, "rankings": rows}, h)
    tmp.replace(path)
    return path


def load_run(step: str, state: str, method: str) -> dict:
    with gzip.open(run_path(step, state, method), "rt", encoding="utf-8") as h:
        return json.load(h)


def exists(step: str, state: str, method: str) -> bool:
    return run_path(step, state, method).exists()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
