"""Independent checks of the opt-in host block relocation path and TSV timing."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


PAGE = 4096
SENSE = 2_720_000
PROGRAM = 20_000_000
ERASE = 100_000_000
CORE = 256_000  # 4096 bytes at 16 bytes/ns, in ps


def read(*pages):
    return f"READ rolling {len(pages)} " + " ".join(f"{p * PAGE} {PAGE}" for p in pages)


def run(server, root, name, pages, commands, threshold, links, dies=2, grade=1, spares=None):
    image, trace = (root / f"{name}.{suffix}" for suffix in ("pages", "trace"))
    image.write_text("\n".join(map(str, pages)) + "\n")
    command = [server, str(image), "--ftl", *map(str, (threshold, dies, links, SENSE, PROGRAM, ERASE, grade))]
    if spares is not None:
        command.extend(["--pool", str(spares)])
    result = subprocess.run(
        command,
        input="\n".join([*commands, "QUIT", ""]), text=True, capture_output=True,
        env={**os.environ, "HBF_FTL_TRACE": str(trace)}, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    rows = [line.split() for line in result.stdout.splitlines()]
    events = [line.split() for line in trace.read_text().splitlines()]
    return rows, events


def select(rows, tag):
    return [tuple(map(int, row[1:])) for row in rows if row[0] == tag]


def nand(events, action):
    return [tuple(map(int, row[2:])) for row in events if row[:2] == ["NAND", action]]


def check_core(events):
    last = {}
    for channel, link, arrival, start, end in select(events, "CORE"):
        key = channel, link
        assert start == max(arrival, last.get(key, 0)) and end == start + CORE
        last[key] = end


def check_migration(events, source, destination, page_count, start, commit):
    starts = [row for row in nand(events, "sense-issue") if start <= row[0] <= commit]
    # A different die may make progress during the migration.
    source_senses = [row for row in starts if row[2:5] == (0, 0, 0)]
    assert source_senses and all(row[5] == source for row in source_senses)
    for action, count in (("erase", 1), ("program", page_count)):
        issue = [row for row in nand(events, f"{action}-issue") if start <= row[0] <= commit]
        finish = [row for row in nand(events, f"{action}-finish") if start <= row[0] <= commit]
        assert len(issue) == len(finish) == count
        assert all(row[2:6] == (0, 0, 0, destination) for row in issue + finish)
        for p, (a, b) in enumerate(zip(issue, finish)):
            assert a[1:] == b[1:] and a[-1] == p and a[0] < b[0] < commit
            assert b[0] - a[0] == (ERASE if action == "erase" else PROGRAM + CORE)


def check_physical_senses(server, root):
    cmds = ["RD-PHYS", "MAP 0"]
    for _ in range(3):
        cmds.extend(["BEGIN", "READ rolling 1 0 64", "READ rolling 1 262144 64",
                     "DRAIN", "RD-PHYS", "FTL", "MAP 0"])
    rows, events = run(server, root, "physical-senses", [0, 64, 128], cmds, 2, 2, spares=1)
    assert select(rows, "RD-PHYS") == [(0,) * 7] + [(2*n, n, 3*n, 3, n, n, n) for n in (1, 2, 3)]
    maps = [r[2:6] for r in select(rows, "MAP")]
    assert maps == [(0, 0, 0, 0), (0, 0, 0, 32)] * 2
    starts, commits = select(events, "START"), select(events, "COMMIT")
    issues, erases = nand(events, "sense-issue"), nand(events, "erase-finish")
    assert len(issues) == 9 and len(erases) == 3 and len(starts) == len(commits) == 3
    prev = 0
    for n, (start, commit) in enumerate(zip(starts, commits)):
        foreground = [r for r in issues if prev <= r[0] < start[2]]
        copy = [r for r in issues if start[2] <= r[0] < commit[2]]
        assert [(r[2:6], r[-1]) for r in foreground] == [(maps[n], 0), (maps[n], 1)]
        assert [(r[2:6], r[-1]) for r in copy] == [(maps[n], 2)]
        assert start[2] <= erases[n][0] < commit[2] and erases[n][2:6] == maps[n+1]
        hits = {r[-1] for r in nand(events, "cache-hit") if start[2] <= r[0] < commit[2] and r[2:6] == maps[n]}
        assert {0, 1} <= hits
        prev = commit[2]
    assert select(rows, "FTL")[-1] == (3, 9, 9, 3, 3, 0)
    # A disabled demand trigger still exposes physical senses and peak epoch.
    rows, _ = run(server, root, "no-sense-trigger", [0, 64], [read(0), read(64), "RD-PHYS"], 0, 2)
    assert select(rows, "RD-PHYS") == [(2, 0, 2, 2, 0, 0, 0)]


def check_single_stack(server, root):
    # Four die IDs per channel. Heights alternate channels, so each of the
    # eight independent dies has its own thermal node in this package.
    heights = [0, 2, 4, 6, 1, 3, 5, 7]
    by_lane = [[ch + 32 * die + 128 * row for row in range(1 + ch * 4 + die)]
               for ch in range(2) for die in range(4)]
    pages = [page for group in by_lane for page in group]
    image, thermal = root / "single.pages", root / "single.thermal"
    image.write_text("".join(f"{page}\n" for page in sorted(pages)))

    def simulate(dies, layers, mapping, command):
        thermal.write_text(f"layers {layers} ambient_mC 45000 capacity_nJ_per_K 300000000 "
                           "vertical_uW_per_K 500000 sink_uW_per_K 500000 sample_ps 500000 "
                           "sense_pJ 262144 program_pJ 4915200 erase_pJ 131000000 lane_layers "
                           + " ".join(map(str, mapping)) + " layer_power_uW " + " ".join(["0"] * layers))
        return subprocess.run([server, str(image), "--ftl", "0", str(dies), "1", str(SENSE),
                               str(PROGRAM), str(ERASE), "1", "--ocp-single-stack", "--retention",
                               "86400000000000000", "85000", "1040", "--thermal-profile", str(thermal)],
                              input=command, text=True, capture_output=True, timeout=25)

    result = simulate(4, 8, heights, "\n".join([read(*pages), "DRAIN", *(f"THERM {i}" for i in range(8)), "QUIT", ""]))
    assert result.returncode == 0, result.stderr
    by_height = {int(r[1]): list(map(int, r[4:])) for row in result.stdout.splitlines()
                 if (r := row.split())[0] == "THERM"}
    assert by_height == {h: [len(group), 0, 0] for h, group in zip(heights, by_lane)}
    for dies, layers, mapping, reason in [(4, 8, [0, 2, 4, 6] * 2, "distinct physical heights"),
                                         (8, 8, list(range(8)) * 2, "two-bit"),
                                         (4, 9, heights, "speed grade stack limit")]:
        rejected = simulate(dies, layers, mapping, "QUIT\n")
        assert rejected.returncode != 0 and "READY" not in rejected.stdout and reason in rejected.stderr


def main():
    server = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        check_single_stack(server, root)
        check_physical_senses(server, root)
        for links in (1, 2):
            rows, events = run(server, root, f"links-{links}", [0, 32], [read(0, 32)], 0, links)
            check_core(events)
            assert [r[3] for r in nand(events, "sense-issue")] == [0, 1]
            transfers = select(events, "CORE")
            assert [r[1] for r in transfers] == ([0, 0] if links == 1 else [0, 1])
            assert (transfers[1][3] > transfers[1][2]) == (links == 1)
            assert select(rows, "READ")[0][1:] == (2, 0, 0, 2)

        for dies in (1, 2, 8, 16):
            stride = 32 * dies
            rows, events = run(server, root, f"dies-{dies}", [0, 1, stride],
                               [read(0, stride, 1)], 0, dies, dies, grade=2 if dies == 16 else 1)
            check_core(events)
            issues = {(r[2], r[-1]): r[0] for r in nand(events, "sense-issue")}
            ends = {(r[2], r[-1]): r[0] for r in nand(events, "sense-finish")}
            assert issues[(0, 1)] >= ends[(0, 0)]  # same bank
            assert issues[(1, 0)] < ends[(0, 0)]   # independent UCIe channel
            assert select(rows, "READ")[0][1:] == (3, 0, 0, 3)
        invalid = subprocess.run([server, str(root / "dies-16.pages"), "--ftl", "0", "16", "1",
                                  str(SENSE), str(PROGRAM), str(ERASE), "1"],
                                 input="", text=True, capture_output=True, timeout=30)
        assert invalid.returncode != 0 and "stack limit" in invalid.stderr

        for dies, grade, spares in ((8, 1, 1), (16, 2, 17)):
            # Last bank of the highest die moves to bank zero of the same die.
            stride = 32 * dies
            first = stride - 2
            rows, events = run(server, root, f"pool-{dies}", [first, first + stride],
                               [f"MAP {first}", read(first, first + stride), "POOL", "DRAIN",
                                f"MAP {first}", read(first), "POOL", "FTL", "WEAR"],
                               2, dies, dies, grade, spares)
            assert select(rows, "MAP") == [(first, 0, 0, dies - 1, 15, 0, 0),
                                            (first, 1, 0, dies - 1, 0, 64 // dies, 0)]
            initial, settled = select(rows, "POOL")
            reserve = dies * 2 * spares
            rounded = dies * 2 * ((spares + 15) // 16) * 16
            assert initial == (1, reserve - 1, 1, reserve, 2048, 2048 + rounded, rounded - reserve)
            assert settled == (1, reserve, 0, reserve, 2048, 2048 + rounded, rounded - reserve)
            assert select(rows, "WEAR") == [(2, 2, 1)]
            assert select(rows, "FTL")[0][:4] == (1, 2, 2, 1)
            assert all(r[2:5] == (0, dies - 1, 0) for r in nand(events, "program-issue"))
            check_core(events)

        rows, events = run(server, root, "other-banks", [0, 2], [read(0, 2)], 0, 2)
        assert max(r[0] for r in nand(events, "sense-issue")) < min(r[0] for r in nand(events, "sense-finish"))
        assert [r[1] for r in select(events, "CORE")] == [0, 0]
        check_core(events)

        requests = ["BEGIN", "MAP 0", "READ rolling 1 0 2048", "READ rolling 1 2048 2048",
                    "FTL", read(64), "MAP 0", "FTL", "WAIT 10", read(32, 128), "MAP 128",
                    read(0), "DRAIN", "MAP 0", "FTL"]
        rows, events = run(server, root, "wrap", [0, 32, 64, 128], requests, 2, 2)
        stats = select(rows, "READ")
        assert [r[1] for r in stats] == [1, 0, 1, 2, 1]
        assert select(rows, "MAP") == [(0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0),
                                        (128, 1, 0, 0, 0, 32, 2), (0, 2, 0, 0, 0, 0, 0)]
        first_stats, pending, final = select(rows, "FTL")
        assert first_stats == (0, 0, 0, 0, 0, 0)
        assert pending == (0, 0, 0, 0, 0, 1)
        assert final[:4] == (2, 6, 6, 2) and 1 <= final[4] <= 6 and final[5] == 0
        starts, commits = select(events, "START"), select(events, "COMMIT")
        assert [(p, g) for p, g, _ in starts] == [(0, 0), (0, 1)]
        assert [(p, g) for p, g, _ in commits] == [(0, 1), (0, 2)]
        for index, (start, commit) in enumerate(zip(starts, commits)):
            check_migration(events, 32 * index, 32 * (1 - index), 3, start[2], commit[2])
        completion = {address // PAGE: tick for address, _, tick in select(rows, "PAGE")}
        assert completion[32] < commits[0][2] < completion[128]
        tick_at_refresh = stats[2][0]
        assert select(rows, "WAIT") == [(tick_at_refresh + 11,)]
        assert len(nand(events, "sense-issue")) == sum(r[1] for r in stats) + final[4]
        check_core(events)

    print("PASS demand sense accounting, copy-before-commit, slot reuse, and shared/split TSV timing")


if __name__ == "__main__":
    main()
