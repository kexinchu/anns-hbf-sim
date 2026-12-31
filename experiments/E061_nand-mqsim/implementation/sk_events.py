"""SK §III-C event checks. Prefix runs use only synthetic GPU SQ records."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys


def read_ids(path):
    with path.open() as f:
        return {int(d["id"]): {k: int(v) if k != "kind" else v for k, v in d.items()}
                for d in csv.DictReader(f)}


def main(replay, out):
    if not __debug__:
        raise ValueError("run with assertions enabled")
    exe, root = Path(replay).resolve(), Path(out)
    root.mkdir()
    with (root / "fees.csv").open("x") as f:
        print("rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks", file=f)
        for i in range(32):
            n = 524288 if i % 2 == 0 else (11559448 - 16 * 524288) // 16 + (i // 2 < 8)
            for rep in (0, 1):
                print(f"{rep},{i//2},{i%2},{n},1,1,1,1,1", file=f)
    rows = {}
    for rep, (name, pages, spacing) in enumerate([
        ("four", [0, 16, 256, 2048], 1), ("reuse", [0, 0, 1, 0], 1_000_000)
    ]):
        (root / f"commands{rep}.bin").write_bytes(b"".join(
            struct.pack("<4I", p // 16 * 64, i, 64 + p % 16, 1) for i, p in enumerate(pages)))
        dst = root / name
        cmd = [exe, "--nand", "independent", "--limits", 8, spacing, 4096, 1000, "--gpu-sq",
               root, rep, 2, 0, dst, len(pages)]
        with (root / f"{name}.log").open("x") as f:
            print(*cmd, file=f, flush=True)
            subprocess.run(list(map(str, cmd)), check=True, stdout=f, stderr=subprocess.STDOUT, timeout=20)
        host, media = read_ids(dst / "trace.csv"), read_ids(dst / "nand.csv")
        assert len(host) == len(media) == len(pages)
        rows[name] = [host[i] | media[i] for i in sorted(host)]
        assert [r["page"] for r in rows[name]] == pages
        for t in rows[name]:
            assert t["core_end"] - t["core_start"] == 32_000
            assert t["finish"] - t["core_end"] == 2_000
            assert t["decode"] - t["finish"] == 100_000
            assert t["done"] - t["response"] == 24_334
    cold, other_die, other_plane, same_plane = rows["four"]
    a, join, _, hit = rows["reuse"]
    assert cold["done"] - cold["offer"] == a["done"] - a["offer"] == 2_181_397
    assert other_die["core_start"] == other_die["media"]
    assert other_die["response"] > other_die["egress"]
    assert other_plane["core_start"] == cold["core_end"] > other_plane["media"]
    assert same_plane["sense"] == cold["media"] < cold["finish"]
    assert same_plane["done"] - cold["offer"] == 4_181_397
    assert [t["kind"] for t in (a, join, hit)] == ["miss", "join", "hit"]
    assert join["command"] == a["command"] == hit["command"]
    assert join["core_start"] == a["core_end"]
    assert hit["done"] - hit["offer"] == 181_397
    summary = {
        "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "cold_ps": cold["done"] - cold["offer"],
        "other_die_return_from_decode_ps": other_die["done"] - other_die["decode"],
        "other_plane_core_wait_ps": other_plane["core_start"] - other_plane["media"],
        "same_plane_second_from_first_offer_ps": same_plane["done"] - cold["offer"],
        "same_plane_second_from_own_offer_ps": same_plane["done"] - same_plane["offer"],
        "hit_ps": hit["done"] - hit["offer"],
    }
    (root / "checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main(*sys.argv[1:])
