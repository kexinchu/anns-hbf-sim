#!/usr/bin/env python3
"""Write a local-only manifest of bulky experiment result files.

These files stay on disk and are ignored by Git. The manifest records path,
size and SHA-256 so a later clone can tell which payloads are missing.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "manifests" / "experiment-raw-local.jsonl"
BULKY = {
    ".npz",
    ".bin",
    ".i32",
    ".u32",
    ".u16",
    ".u8",
    ".i8",
    ".u64",
    ".i64",
    ".f16",
    ".npy",
    ".gz",
    ".z",
    ".sqlite",
    ".nsys-rep",
    ".so",
    ".o",
    ".cubin",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    experiments = ROOT / "experiments"
    for dirpath, dirnames, filenames in os.walk(experiments):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(ROOT).as_posix()
            if "/results/" not in rel:
                continue
            if path.suffix.lower() not in BULKY:
                continue
            rows.append(
                {
                    "path": rel,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "storage": "local-only",
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    total = sum(row["bytes"] for row in rows)
    print(f"wrote {len(rows)} entries, {total} bytes -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
