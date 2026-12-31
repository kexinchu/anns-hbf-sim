"""Check a corrected NAND read, its valid status/data, and the host's actual relocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


PAGE = 4096
PAGES = (0, 1, 64, 128)


def exercise(server, out, name, threshold, ordinal, sequence, options=(), terminal=False):
    directory = out / name
    directory.mkdir()
    image, backing, trace = (directory / filename for filename in ("image", "data", "events"))
    image.write_text("".join(f"{p}\n" for p in PAGES))
    contents = {p: hashlib.shake_256(f"ECC page {p}".encode()).digest(PAGE) for p in PAGES}
    backing.write_bytes(b"".join(contents.values()))
    args = [str(server), str(image), "--ftl", str(threshold), "2", "1", "2720000", "20000000", "100000000"]
    if ordinal:
        args += ["--cecc-at", "64", str(ordinal)]
    args.extend(options)
    transcript, expected = ["CECC"], []
    for n, group in enumerate(sequence):
        # Read whole pages and unaligned-in-page 64-byte multiples on the normal API.
        offset, size = (0, PAGE) if n % 2 == 0 else (192, 128)
        transcript.append(f"READ rolling {len(group)} " + " ".join(f"{p*PAGE+offset} {size}" for p in group))
        expected.extend((p, offset, size) for p in group)
        transcript.extend(("CECC", "DRAIN", "CECC", "FTL", "RD-PHYS", "MAP 64", "MEDIA-MAP 64"))
    proc = subprocess.run(args, text=True, capture_output=True, input="\n".join(transcript + ["QUIT"])+"\n",
                          env={**os.environ, "HBF_FTL_TRACE": str(trace), "HBF_PAYLOAD_IMAGE": str(backing)},
                          timeout=30)
    rows = [line.split() for line in proc.stdout.splitlines()]
    events = [line.split() for line in trace.read_text().splitlines()]
    def records(source, tag):
        return [list(map(int, line[1:])) for line in source if line[0] == tag]
    warnings = records(events, "CECC-SENSE")
    deliveries = records(events, "CECC-HOST")
    starts, commits = records(events, "START"), records(events, "COMMIT")
    counters = records(rows, "CECC")
    pages = []
    for row in rows:
        if row[0] == "PAGE":
            page, offset = divmod(int(row[1]), PAGE)
            length = int(row[2])
            assert bytes.fromhex(row[4]) == contents[page][offset:offset+length]
            pages.append((page, offset, length))
    assert sorted(pages) == sorted(expected)
    assert counters[0] == [0, 0, 0]
    assert len(warnings) == len(deliveries)
    if warnings:
        page, physical, count, reason, sampled_at = warnings[0]
        request, first, status, delivered_reason, notified_at = deliveries[0]
        assert (page, first, status, delivered_reason) == (64, 0, 5, reason)
        assert sampled_at < notified_at and count > 0
        assert reason == (1 if threshold and count > threshold else 2)
        # Rebuild this physical block's count and target page from raw NAND events.
        observed = 0
        for e in events:
            if e[:1] == ["CECC-SENSE"]:
                break
            if e[0] == "NAND":
                ch, die, bank, block, row = map(int, e[4:9])
                slot = ((block*256*32 + die*16 + bank)*2 + ch)
                if slot == physical:
                    if e[1] == "erase-finish":
                        observed = 0
                    if e[1] == "sense-issue":
                        observed += 1
        assert observed == count
        assert any(e[:2] == ["NAND", "sense-finish"] and int(e[2]) == sampled_at and int(e[8]) == 1
                   for e in events)
        assert (request in {r[0] for r in records(events, "FG-ISSUE")}) == (name != "during_copy")
    if terminal:
        retired = records(events, "RETIRE-SLOT")
        assert proc.returncode == 0 and warnings and not commits and len(retired) == 1
        assert records(rows, "MEDIA-MAP")[-1][1] == 0
        assert counters[-1] == [1, 1, 0]
        return dict(retired_slot=retired[0], valid_returned_pages=len(pages), generated=warnings,
                    received=deliveries, starts=starts, commits=commits)
    assert proc.returncode == 0, proc.stderr
    assert len(warnings) == (ordinal is not None and name != "never_sensed_twice")
    assert counters[-1] == [len(warnings)] * 3
    ftl = records(rows, "FTL")[-1]
    ledger = records(rows, "RD-PHYS")[-1]
    assert ftl[0] == len(commits) == len(starts)
    assert ledger[2] == sum(e[:2] == ["NAND","sense-issue"] for e in events)
    assert ftl[3] == sum(e[:2] == ["NAND","erase-finish"] for e in events)
    if name == "during_copy":
        assert starts[0][2] < deliveries[0][-1] < commits[0][2] and len(commits) == 1
        assert warnings[0][3] == 1 and ledger[-1] > 0
    elif warnings:
        notified = deliveries[0][-1]
        assert any(logical == 0 and t >= notified for logical, generation, t in starts)
        if threshold == 0:
            assert [c[:2] for c in commits] == [[0, 1]]
    else:
        assert not commits
    nominal, real = records(rows, "MAP"), records(rows, "MEDIA-MAP")
    if name == "after_device_replacement":
        assert nominal[0][1] == real[0][1] == 1 and nominal[0][5] != real[0][5]
        assert warnings[0][1] == ((real[0][5]*256*32 + real[0][3]*16 + real[0][4])*2 + real[0][2])
    if name == "cache_eviction":
        assert counters[1:7] == [[0,0,0]] * 6
    return dict(valid_returned_pages=len(pages), generated=warnings, received=deliveries,
                final=ftl, physical_ledger=ledger, starts=starts, commits=commits,
                mapped_block_after_each_drain=[r[5] for r in real])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    server = args.server.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        early = [[64,1,0], [64], [128,1]]
        pool = ["--pool","1"]
        cases = {
            "no_fault": (0, None, early, pool),
            "early_block_health": (0, 1, early, pool),
            "dedicated_spare": (0, 1, early, []),
            "never_sensed_twice": (0, 2, [[64]] * 4, pool),
            "cache_eviction": (0, 2, [[64],[64],[64],[0],[128],[64],[64]], pool),
            "during_copy": (1, 1, [[0]], pool),
            "after_device_replacement": (2, 2, [[0,64],[64],[0,128]], pool + [
                "--device-spares-per-bank","1","--program-fault","0","unusable","1"]),
            "failed_publication": (0, 1, [[64]], pool + ["--program-fault","0","unusable","1"], True)
        }
        result = {name: exercise(server, root, name, *params) for name, params in cases.items()}
    if args.json:
        args.json.write_text(json.dumps(dict(server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                                             scenarios=result), indent=2) + "\n")
    print("PASS corrected read response, valid payload, physical warning origin, FTL publication and failure paths")


if __name__ == "__main__":
    main()
