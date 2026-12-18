"""results/v2_steps/MANIFEST.md: one line per large cache artifact (path, size, checksum, recreate command).

Usage: python -m v2.manifest <path-in-cache> "<command that recreates it>"
A directory gets one line; its checksum is sha256 over the sorted "relative-path sha256" lines of its files.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from .registry import RESULTS
from .runs import sha256_file

MANIFEST = RESULTS / "MANIFEST.md"
HEAD = (
    "# Cache manifest\n\n"
    "Large files of the v2 step run stay under /mnt/cache/taghavi/saadi_v2/ (plan, \"Environment and storage\").\n"
    "One line each: path, size, checksum (sha256; a directory: sha256 over its sorted per-file sha256 list), and the command that recreates it.\n\n"
    "| Path | Size | sha256 | Recreate with |\n|---|---|---|---|\n"
)


def describe(path: Path) -> tuple[int, str]:
    if path.is_file():
        return path.stat().st_size, sha256_file(path)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    h = hashlib.sha256()
    size = 0
    for p in files:
        size += p.stat().st_size
        h.update(f"{p.relative_to(path)} {sha256_file(p)}\n".encode())
    return size, h.hexdigest()


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def upsert(path: str, command: str) -> None:
    p = Path(path)
    size, digest = describe(p)
    lines = MANIFEST.read_text().splitlines()[len(HEAD.splitlines()):] if MANIFEST.exists() else []
    lines = [l for l in lines if not l.startswith(f"| {p} |")]
    lines.append(f"| {p} | {human(size)} | {digest} | `{command}` |")
    MANIFEST.write_text(HEAD + "\n".join(sorted(lines)) + "\n")


if __name__ == "__main__":
    upsert(sys.argv[1], sys.argv[2])
