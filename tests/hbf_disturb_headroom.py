"""Independently reconstruct physical erase epochs while checking every returned sector."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from hbf_ftl_contract import PAGE, SENSE, PROGRAM, ERASE


STRIDE = 64  # Two channels, two dies, 16 banks.
NEXT_BLOCK = 256 * STRIDE
BLOCK_PAGES = {
    0: (0, 1, 2, 3),
    NEXT_BLOCK: (0, 2),  # One zero-filled hole is programmed and copied.
    32: (0, 1),
    1: (0, 1, 2, 3),
}
THRESHOLD = 6


def block_key(first):
    return first % 2, first // 32 % 2, first // 2 % 16, first // NEXT_BLOCK


def trace_ledger(lines, guarded, timed):
    epochs = Counter()
    counts = Counter()
    copies = Counter()
    active = {}
    limits_checked = set()
    for line in lines:
        fields = line.split()
        if fields[0] == "RESERVE":
            logical, source, _, _ = map(int, fields[1:])
            key = block_key(source)
            prefix = max(BLOCK_PAGES[logical]) + 1
            limit = THRESHOLD - prefix if guarded else THRESHOLD
            # Before any copy, the source has seen foreground senses only.
            assert epochs[key] <= limit if timed else epochs[key] == limit
            if epochs[key] == limit:
                limits_checked.add(prefix)
            assert key not in active
            active[key] = logical
            counts["migrations"] += 1
        elif fields[0] == "COMMIT":
            logical = int(fields[1])
            source, = [k for k, owner in active.items() if owner == logical]
            del active[source]
            copies.pop(source, None)
        elif fields[0] == "NAND":
            key = tuple(map(int, fields[4:8]))
            if fields[1] == "sense-issue":
                epochs[key] += 1
                counts["peak"] = max(counts["peak"], epochs[key])
                counts["at_threshold"] += epochs[key] == THRESHOLD
                counts["over_epochs"] += epochs[key] == THRESHOLD + 1
                counts["over_senses"] += epochs[key] > THRESHOLD
                if key in active:
                    counts["copy"] += 1
                    copies[key] += 1
                    assert copies[key] <= max(BLOCK_PAGES[active[key]]) + 1
                else:
                    counts["demand"] += 1
            elif fields[1] == "erase-finish":
                counts["reused_erase"] += key in epochs
                epochs.pop(key, None)
            elif fields[1] == "cache-hit":
                counts["cache_hits"] += 1
    assert not active and counts["reused_erase"] > 0 and counts["cache_hits"] > 0
    return counts, sorted(limits_checked)


def exercise(server, root, label, guarded, timed=False):
    pages = sorted(first + STRIDE * offset for first, offsets in BLOCK_PAGES.items() for offset in offsets)
    data = {p: hashlib.shake_256(str(p).encode()).digest(PAGE) for p in pages}
    image = root / "image"
    image.write_text("".join(f"{p}\n" for p in pages))
    payload = root / "data"
    payload.write_bytes(b"".join(data.values()))
    trace = root / (label + ".trace")
    command = [server, str(image), "--ftl", *map(str, (THRESHOLD, 2, 1, SENSE, PROGRAM, ERASE)),
               "--pool", "1"]
    if guarded:
        command.append("--disturb-headroom")
    if timed:
        command += ["--retention", "10000000000", "85000", "0", "--retention-lead", "1000000000"]
    transcript, expected = [], []
    for phase in range(18):
        # Concurrent slices, same-die competing blocks, alternating cache pressure.
        targets = pages[phase % 3::2] if phase % 2 else pages[::-1]
        ranges = []
        batch = {}
        for i, page in enumerate(targets):
            offset = ((phase * 7 + i) % 62) * 64
            size = 64 if i % 2 else 128
            address = page * PAGE + offset
            ranges.extend((str(address), str(size)))
            batch[address] = data[page][offset:offset + size]
        expected.append(batch)
        policy = ("bank", "rolling", "wave")[phase % 3]
        transcript.extend(["BEGIN", f"READ {policy} {len(targets)} " + " ".join(ranges)])
        if phase == 0 and timed:
            transcript.append("WAIT 9000000000")
    transcript += ["DRAIN", "RD-PHYS", "FTL", "WEAR", "POOL"]
    if timed:
        transcript += ["RET", "RET-LATE"]
    out = subprocess.run(command, input="\n".join(transcript + ["QUIT", ""]), text=True,
                         capture_output=True, timeout=40, check=False,
                         env={**os.environ, "HBF_PAYLOAD_IMAGE": str(payload), "HBF_FTL_TRACE": str(trace)})
    assert out.returncode == 0, out.stderr
    phases = 0
    received = {}
    stats = {}
    for line in out.stdout.splitlines():
        op, *fields = line.split()
        if op == "PAGE":
            address, size = map(int, fields[:2])
            assert address not in received
            received[address] = bytes.fromhex(fields[3])
            assert size == len(received[address])
        elif op == "READ":
            assert received == expected[phases]
            received = {}
            phases += 1
        elif op in {"RD-PHYS", "FTL", "DRAIN", "WEAR", "POOL", "RET", "RET-LATE"}:
            stats[op] = list(map(int, fields))
    assert phases == len(expected) and not received
    ledger, prefixes = trace_ledger(trace.read_text().splitlines(), guarded, timed)
    assert stats["RD-PHYS"] == [
        ledger["demand"], ledger["copy"], ledger["demand"] + ledger["copy"], ledger["peak"],
        ledger["at_threshold"], ledger["over_epochs"], ledger["over_senses"]]
    assert stats["FTL"][0] == stats["FTL"][3] == ledger["migrations"] and stats["FTL"][5] == 0
    assert stats["FTL"][4] == ledger["copy"] and stats["FTL"][1] == stats["FTL"][2]
    assert stats["POOL"][1:4] == [4, 0, 4]
    if guarded:
        assert ledger["peak"] <= THRESHOLD and not ledger["over_epochs"]
        assert 3 in prefixes and 4 in prefixes
    else:
        assert ledger["over_epochs"] > 0
    if timed:
        assert stats["RET"][1] > 0 and stats["RET"][2] > 0
    return dict(checked_payloads=sum(map(len, expected)), trigger_prefixes=prefixes,
                independent_trace=dict(ledger), server=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    server = str(args.server.resolve())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = {"threshold": THRESHOLD}
        for name, guarded, timed in (("default", False, False), ("strict", True, False),
                                     ("strict_with_retention", True, True)):
            result[name] = exercise(server, root, name, guarded, timed)
        assert result["strict"]["server"]["FTL"][0] > result["default"]["server"]["FTL"][0]
        # One listed page at row 2 requires a three-page prefix for relocation.
        (root / "sparse").write_text(f"{2 * STRIDE}\n")
        for threshold, flags in [(0, ["--disturb-headroom"]), (3, ["--disturb-headroom"]),
                                 (6, ["--disturb-headroom"] * 2)]:
            proc = subprocess.run([server, str(root / "sparse"), "--ftl", str(threshold), "2", "1",
                                   *map(str, (SENSE, PROGRAM, ERASE)), *flags], input="QUIT\n",
                                  text=True, capture_output=True, timeout=20)
            assert proc.returncode != 0 and "READY" not in proc.stdout and proc.stderr
    report = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
