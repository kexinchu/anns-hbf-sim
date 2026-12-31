"""Differentially replay overlapping readers across ownership changes of a shared spare."""

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE, STRIDE, ROW = 4096, 32, 8192
# Both channels have different logical owners in the same bank, with unlike lengths.
BLOCKS = {0: 3, 1: 3, ROW: 2, ROW + 1: 2, 2 * ROW: 3, 2 * ROW + 1: 3}


def workload(data):
    commands, expected = [], {}
    tag = 0
    for phase in range(18):
        family = (0, ROW, 2 * ROW)[phase % 3]
        for channel in (0, 1):
            block = family + channel
            pages = [block + i * STRIDE for i in range(BLOCKS[block])]
            for duplicate in range(2):
                fields = []
                for index, page in enumerate(pages):
                    offset = ((phase + index + duplicate) % 48) * 64
                    count = 64 * (1 + (phase + duplicate) % 8)
                    fields.extend((page * PAGE + offset, count))
                    expected[(tag, page * PAGE + offset)] = data[page][offset : offset + count]
                commands.append(f"OFFER {tag} {len(pages)} " + " ".join(map(str, fields)))
                tag += 1
        # Fixed caller arrival times for all arms. The long gap covers program
        # starts, while the short one queues more readers against active copies.
        commands.append(f"WAIT {(20_000_000, 90_000_000, 140_000_000)[phase % 3] - 1}")
    # Read every sector of every final logical owner, including sectors that
    # earlier partial requests never covered.
    commands.append(f"OFFER {tag} {len(data)} " + " ".join(f"{p * PAGE} {PAGE}" for p in data))
    expected.update({(tag, p * PAGE): raw for p, raw in data.items()})
    commands.extend(["DRAIN", "POLL NEXT", "FTL", "RD-PHYS", *(f"MAP {b}" for b in BLOCKS), "QUIT"])
    return commands, expected


def ledger(lines, arrivals):
    active, filled, generations = {}, set(), Counter()
    live = {b: b for b in BLOCKS}
    owners = defaultdict(set, {b: {b} for b in BLOCKS})
    counts = Counter()
    ready_intervals = []
    for line in lines:
        f = line.split()
        if f[0] == "RESERVE":
            b, src, dst, tick = map(int, f[1:])
            lane = b % 2
            assert lane not in active and live[b] == src and dst not in live.values()
            active[lane] = (b, src, dst, tick)
        elif f[0] == "FG-ISSUE":
            _, address, _, _ = map(int, f[1:])
            assert (address // PAGE) % 2 not in active
        elif f[0] == "COMMIT":
            b, gen, tick = map(int, f[1:])
            previous, src, dst, start = active.pop(b % 2)
            generations[b] += 1
            assert previous == b and gen == generations[b] and live[b] == src
            live[b] = dst
            owners[dst].add(b)
            ready_intervals.append((b, start, tick))
        elif f[0] == "NAND":
            tick, _, channel, die, bank, row, offset = map(int, f[2:])
            assert die == 0
            physical = row * ROW + bank * 2 + channel
            addr = (physical, offset)
            action = f[1]
            if action in ("cache-hit", "sense-issue", "sense-finish"):
                assert physical in live.values(), (tick, action, addr)
                if channel in active:
                    assert physical == active[channel][1]
                if action == "cache-hit":
                    # A hit must come from a completed fill since the last
                    # invalidating write, even when the same slot has a new owner.
                    assert addr in filled, (tick, action, addr)
                    counts["cache_hits"] += 1
                elif action == "sense-finish":
                    filled.add(addr)
                else:
                    counts["copy_senses" if channel in active else "demand_senses"] += 1
            if action in ("program-issue", "erase-issue", "program-finish", "erase-finish"):
                assert channel in active and physical == active[channel][2]
                if action == "erase-finish":
                    filled = {a for a in filled if a[0] != physical}
                elif action == "program-finish":
                    filled.discard(addr)
    assert not active
    counts["max_distinct_slot_owners"] = max(map(len, owners.values()))
    counts["commits"] = sum(generations.values())
    for owner, arrival, ready in arrivals:
        for block, start, end in ready_intervals:
            if block == owner and start < arrival < end:
                assert ready > end, (owner, arrival, ready, end)
                counts["arrivals_during_own_relocation"] += 1
    return dict(counts), live, generations


def simulate(root, server, name, threshold, options, corruption=False):
    data = {
        p: hashlib.shake_256(f"owner-and-offset:{p}".encode()).digest(PAGE)
        for p in sorted(b + i * STRIDE for b, length in BLOCKS.items() for i in range(length))
    }
    (root / "pages").write_text("".join(f"{p}\n" for p in data))
    (root / "data").write_bytes(b"".join(data.values()))
    commands, expected = workload(data)
    trace = root / (name + ".trace")
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(root / "data"))
    if corruption:
        env["HBF_PAYLOAD_FAULT_COPY_PAGE"] = "0"
    result = subprocess.run(
        [
            server,
            root / "pages",
            "--ftl",
            str(threshold),
            "1",
            "1",
            "2720000",
            "20000000",
            "100000000",
            "--frames",
            "4",
            "--pool",
            "1",
            *options,
        ],
        input="\n".join(commands) + "\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=25,
    )
    assert result.returncode == 0, result.stderr
    got, offered, arrivals, mapping = {}, {}, [], {}
    for line in result.stdout.splitlines():
        f = line.split()
        if f[0] == "OFFER":
            tag, tick = map(int, f[1:])
            assert tag not in offered
            offered[tag] = tick
        elif f[0] == "ASYNC-PAGE":
            tag, addr, count, ready = map(int, f[1:5])
            key = tag, addr
            assert key not in got and ready >= offered[tag] and count == len(expected[key])
            got[key] = bytes.fromhex(f[5])
            page = addr // PAGE
            arrivals.append((page // ROW * ROW + page % STRIDE, offered[tag], ready))
        elif f[0] == "MAP":
            b, gen, ch, die, bank, row, off = map(int, f[1:])
            assert die == off == 0
            mapping[b] = (gen, row * ROW + bank * 2 + ch)
        elif f[0] == "RD-PHYS":
            demand, copy, total = map(int, f[1:4])
        elif f[0] == "FTL":
            commits = int(f[1])
    mismatches = {k for k in got if got[k] != expected[k]}
    assert got.keys() == expected.keys()
    if corruption:
        # All earlier partial requests happened to miss the damaged sector;
        # the final full-page closure must detect it after the slot changed owners.
        final = (max(offered), 0)
        assert final in mismatches
        for tag, addr in mismatches:
            assert addr == 0 and got[tag, addr] == bytes(64) + expected[tag, addr][64:]
    else:
        assert not mismatches, mismatches
    counts, live, generations = ledger(trace.read_text().splitlines(), arrivals)
    assert mapping == {b: (generations[b], dst) for b, dst in live.items()}
    assert (counts.get("copy_senses", 0), counts["demand_senses"], commits) == (
        copy,
        demand,
        counts["commits"],
    )
    assert total == demand + copy
    if threshold:
        assert counts["max_distinct_slot_owners"] >= 3 and counts["arrivals_during_own_relocation"] > 0
    return dict(
        pages=len(got),
        groups=len(offered),
        bytes=sum(map(len, got.values())),
        wrong_payloads=len(mismatches),
        **counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = {
            name: simulate(Path(tmp), args.server.resolve(), name, threshold, options)
            for name, threshold, options in (
                ("off", 0, []),
                ("demand", 2, []),
                ("headroom", 5, ["--disturb-headroom"]),
            )
        }
        report["corruption_control"] = simulate(Path(tmp), args.server.resolve(), "corrupt", 2, [], True)
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
