"""Short, synthetic functional probes against the exact archived matrix executable."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess

from ledger_review import read, sha


def page(channel, die, lane, block, row):
    return ((((block * 256 + row) * 32 + lane) * 4 + die) * 16 + channel)


def by_id(csv_file):
    with csv_file.open(newline="") as f:
        items = [{k: (v if k == "kind" else int(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    assert sorted(t["id"] for t in items) == list(range(1, len(items)+1))
    return sorted(items, key=lambda t: t["id"])


def reject_overlap(schedules):
    for intervals in schedules.values():
        ordered = sorted(intervals)
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))


def audit(dst, addresses, width, tr, mode):
    stats = read(dst / "stats.json")
    trace, media = by_id(dst / "trace.csv"), by_id(dst / "nand.csv")
    assert stats["drained"] and stats["nand_drained"]
    assert stats["pages"] == len(trace) == len(media) == len(addresses)
    assert stats["pages"] == stats["nand_core_transfers"] == stats["cq_retired"]
    assert stats["core_busy_ps"] == 32000*len(trace)
    assert stats["link_busy_ps"] == 21334*len(trace)
    records = [t | m for t, m in zip(trace, media)]
    slots, groups = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    arbitration, cores, links = defaultdict(list), defaultdict(list), defaultdict(list)
    for r, p in zip(records, addresses, strict=True):
        ch, die, lane, block, row = (r[k] for k in ("channel", "die", "lane", "block", "media_row"))
        assert p == r["page"] == page(ch, die, lane, block, row)
        assert (r["plane"], r["bank"]) == (lane // 4, lane % 4 * 4 + die)
        assert 0 <= lane < 32 and 0 <= ch < 16 and 0 <= die < 4 and 0 <= row < 256
        assert 0 <= block < 256 and r["latch"] in (0, 1)
        assert r["handoff"] >= r["offer"] and r["accepted"] > r["handoff"]
        assert r["core_start"] >= max(r["accepted"], r["valid"])
        assert r["core_end"] == r["core_start"] + 32000 and r["finish"] == r["core_end"] + 2000
        assert r["decode"] == r["finish"] + 100000
        assert r["decode"] <= r["egress"] == r["unpin"] <= r["response"]
        assert r["done"] == r["response"] + 24334
        slots[ch, die, lane, r["latch"]][r["generation"]].append(r)
        cores[ch, die % 2].append((r["core_start"], r["core_end"]))
        links[ch].append((r["response"], r["response"] + 21334))
        if r["kind"] == "miss":
            assert r["sense"] >= r["accepted"]
            assert r["media"] == r["valid"] == r["sense"] + tr*1_000_000
            assert r["arb_release"] == r["finish" if width == 1 or mode == "conservative" else "valid"]
            arbitration[ch, die, lane % (4*width)].append((r["sense"], r["arb_release"]))
            groups[r["command"]].append(r)
        else:
            assert r["sense"] == r["media"] == r["arb_release"] == 0
            if r["kind"] == "join":
                assert r["accepted"] <= r["valid"]
            else:
                assert r["kind"] == "hit" and r["accepted"] >= r["valid"]
    for schedules in (arbitration, cores, links):
        reject_overlap(schedules)
    for generations in slots.values():
        free = 0
        assert sorted(generations) == list(range(1, len(generations) + 1))
        for generation in sorted(generations):
            g = generations[generation]
            owner, = [r for r in g if r["kind"] == "miss"]
            assert owner["sense"] >= free
            assert all((r["page"], r["valid"], r["command"]) ==
                       (owner["page"], owner["valid"], owner["command"]) for r in g)
            free = max(r["unpin"] for r in g)
    assert sorted(groups) == list(range(1, stats["nand_commands"] + 1))
    dies = defaultdict(list)
    for g in groups.values():
        lead = g[0]
        assert all(r["width"] == len(g) for r in g)
        assert len({r["lane"] for r in g}) == len(g)
        assert len({(r["channel"], r["die"], r["media_row"], r["sense"]) for r in g}) == 1
        assert mode == "multiplane" or len(g) == 1
        dies[lead["channel"], lead["die"]].append((lead["sense"], lead["valid"]))
    if mode == "multiplane":
        reject_overlap(dies)
    return records, stats


def review(run, output):
    raw = run / "raw"
    exe = raw / "anns_sg3_replay"
    output.mkdir()
    results = {}
    def case(name, addresses, mode="independent", width=8, tr=2, interval=1000):
        root = output / name
        root.mkdir()
        shutil.copyfile(raw / "input/fees.csv", root / "fees.csv")
        cmds = b"".join(struct.pack("<4I", p//16*64, i, 64+p%16, 1)
                        for i,p in enumerate(addresses))
        (root / "commands0.bin").write_bytes(cmds)
        argv = list(map(str, [exe, "--nand", mode, "--limits", width, interval, 4096, 1000,
                              "--gpu-sq", root, 0, tr, int(width == 1), root / "out", len(addresses)]))
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        (root / "receipt.json").write_text(json.dumps(dict(argv=argv, stderr=proc.stderr,
                                              returncode=proc.returncode, sha256=sha(exe)), indent=2))
        assert proc.returncode == 0, proc.stderr
        rows, m = audit(root / "out", addresses, width, tr, mode)
        results[name] = {k: m[k] for k in ("pages", "senses", "nand_commands", "nand_max_group",
                                           "nand_latch_hits", "nand_latch_joins", "nand_release")}
        return rows
    # A leading miss creates a queue. Exercise the highest lane bit,
    # highest valid 512 GiB address, mixed physical blocks and a duplicate.
    barrier = page(15, 3, 0, 0, 0)
    full = [page(15, 3, lane, 255 - (lane % 3 if lane != 31 else 0), 255) for lane in range(32)]
    assert max(full) == 2**27-1
    r = case("all-32", [barrier, *full, full[-1], page(15,3,31,0,254)], "multiplane")
    assert r[0]["width"] == r[-1]["width"] == 1
    assert all(x["width"] == 32 and x["sense"] == r[0]["valid"] for x in r[1:33])
    assert r[33]["kind"] == "join" and r[-1]["sense"] == r[1]["valid"]
    # An idle die may not wait for a future same-row candidate.
    r = case("no-lookahead", [0, 64, 128, 192], "multiplane", interval=1_000_000)
    assert r[0]["width"] == 1 and r[0]["sense"] == r[0]["accepted"]
    assert r[3]["sense"] >= r[3]["accepted"] > r[0]["valid"]
    # Check the arrival that falls on the end of sensing and late reuse after eviction.
    r = case("tie", [0,0,0,0,2048,4096,0,2048], interval=1_000_000)
    assert r[2]["accepted"] == r[0]["valid"]
    assert [x["kind"] for x in r[:4]] in (["miss", "join", "join", "hit"],
                                          ["miss", "join", "hit", "hit"])
    results["tie"]["at_valid"] = r[2]["kind"]
    # Same repeated, mixed-block requests under every arbitration mode.
    rng = random.Random(226)
    burst = [page(0, 0, rng.choice((0,0,4,8,16,31)), rng.randrange(2), rng.randrange(3))
             for _ in range(180)]
    for p in (1,2,4,8):
        case(f"mixed-{p}", burst, width=p, tr=3)
    case("mixed-multi", burst, mode="multiplane", tr=4)
    case("mixed-conservative", burst, mode="conservative")
    return dict(executable_sha256=sha(exe), cases=results)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("fresh_output", type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.run.resolve(), args.fresh_output.resolve()), indent=2))
