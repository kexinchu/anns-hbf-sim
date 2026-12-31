"""Black-box NAND state, arbitration and HBF transfer contracts. No GPU required."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

sim = Path(sys.argv[1]).resolve()


def rows(path):
    with path.open() as f:
        return {int(row["id"]): {k: (v if k == "kind" else int(v)) for k, v in row.items()}
                for row in csv.DictReader(f)}


def tests(root):
    with (root / "fees.csv").open("w") as f:
        print("rep,batch,group,pages,front_ticks,pre_ticks,free_ticks,busy_ticks,post_ticks", file=f)
        for i in range(32):
            n = 524288 if i % 2 == 0 else (11559448 - 16 * 524288) // 16 + (i // 2 < 8)
            print(f"0,{i//2},{i%2},{n},1,1,1,1,1", file=f)

    def replay(pages, mode="independent", parallel=8, tr=2, issue=1000, fail=False):
        (root / "commands0.bin").write_bytes(b"".join(
            struct.pack("<4I", p // 16 * 64, i, 64 + p % 16, 1) for i, p in enumerate(pages)))
        dst = root / f"run{len(list(root.iterdir()))}"
        argv = [sim, "--nand", mode, "--limits", parallel, issue, 4096, 1000, "--gpu-sq",
                root, 0, tr, int(parallel == 1), dst, len(pages)]
        res = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=45)
        if fail:
            assert res.returncode == 1 and res.stderr, res
            return
        assert res.returncode == 0, (argv, res.stderr)
        st = json.loads((dst / "stats.json").read_text())
        assert st["nand_drained"] and st["drained"]
        assert st["nand_mode"] == mode and st["nand_core_transfers"] == len(pages)
        assert st["nand_command_ps"] == st["nand_commands"] * tr * 10**6
        assert st["nand_plane_sense_ps"] == st["senses"] * tr * 10**6
        assert st["core_busy_ps"] == len(pages) * 32000
        assert st["cache_hits"] == st["nand_latch_joins"] + st["nand_latch_hits"]
        trace, nand = rows(dst / "trace.csv"), rows(dst / "nand.csv")
        assert trace.keys() == nand.keys() == set(range(1, len(pages) + 1))
        r = [trace[i] | nand[i] for i in sorted(trace)]
        core, cmds, owners = {}, {}, {}
        for p, t in zip(pages, r):
            x = p // 16
            assert (t["page"], t["channel"], t["die"], t["bank"], t["plane"], t["lane"]) == (
                p, p % 16, x % 4, x % 16, x // 16 % 8, x // 4 % 32)
            assert t["media_row"] == x // 128 % 256 and t["block"] == x // 32768
            assert t["latch"] in (0, 1) and t["generation"] > 0
            assert t["accepted"] <= t["core_start"] and t["valid"] <= t["core_start"]
            assert t["core_end"] == t["core_start"] + 32000 == t["finish"] - 2000
            assert t["decode"] == t["finish"] + 100000
            assert t["unpin"] == t["egress"] >= t["decode"]
            core.setdefault((t["channel"], t["die"] % 2), []).append((t["core_start"], t["core_end"]))
            key = (t["channel"], t["die"], t["lane"], t["latch"])
            owners.setdefault(key, {}).setdefault(t["generation"], []).append(t)
            if t["kind"] == "miss":
                assert t["accepted"] <= t["sense"]
                assert t["valid"] == t["media"] == t["sense"] + tr * 10**6
                assert t["arb_release"] == t["finish" if mode == "conservative" or parallel == 1 else "media"]
                cmds.setdefault(t["command"], []).append(t)
            else:
                assert t["sense"] == t["media"] == t["arb_release"] == 0
        for intervals in core.values():
            intervals.sort()
            assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
        for generations in owners.values():
            free = 0
            for i, g in enumerate(sorted(generations), 1):
                group = generations[g]
                assert i == g and len({t["page"] for t in group}) == 1
                assert len([t for t in group if t["kind"] == "miss" and t["sense"] >= free]) == 1
                free = max(t["unpin"] for t in group)
        assert len(cmds) == st["nand_commands"]
        for group in cmds.values():
            assert len({(t["channel"], t["die"], t["media_row"], t["sense"]) for t in group}) == 1
            assert len({t["lane"] for t in group}) == len(group)
            assert all(t["width"] == len(group) for t in group)
        return r, st

    for tr in (2, 3, 4):
        r, s = replay([0, 2048], tr=tr)
        assert r[1]["sense"] == r[0]["media"] < r[0]["finish"]
        assert r[1]["done"] - r[0]["done"] == tr * 10**6
        assert [a["latch"] for a in r] == [0, 1]
        assert s["nand_peak_latches"] == 2
        r, _ = replay([0, 2048], mode="conservative", tr=tr)
        assert r[1]["sense"] == r[0]["finish"]
    for n in (1, 2, 4, 8):
        r, s = replay([256 * i for i in range(8)], parallel=n)
        assert s["nand_peak_die_sensing"] == n
        assert all(t["sense"] == t["accepted"] for t in r[:n])
        assert all(t["sense"] == r[i]["arb_release"] for i, t in enumerate(r[n:]))
    r, _ = replay([0, 256, 16, 32, 1])
    assert r[1]["core_start"] == r[0]["core_end"]
    assert r[2]["core_start"] == r[2]["media"]
    assert r[3]["core_start"] == r[1]["core_end"]
    assert r[4]["core_start"] == r[4]["media"]
    r, s = replay([0, 0, 1, 0], issue=10**6)
    assert [a["kind"] for a in r] == ["miss", "join", "miss", "hit"]
    assert s["senses"] == 2 and r[3]["core_start"] == r[3]["accepted"]
    r, s = replay([0, 2048, 4096] + [0] * 110 + [2048] * 7)
    assert s["cache_stalls"] and s["senses"] == 3 and s["nand_latch_joins"] == 117
    assert r[2]["sense"] == max(t["egress"] for t in r if t["page"] == 0)
    assert r[2]["latch"] == r[0]["latch"] and r[2]["generation"] == 2
    r, s = replay([0, 2048, 1, 2, 3, 0, 4096, 4, 5, 2048], issue=10**6)
    assert r[5]["kind"] == "hit" and r[6]["latch"] == r[1]["latch"] and r[9]["kind"] == "miss"
    assert s["nand_latch_evictions"] == 2

    # Different public rows can target the same physical PageID. The leading
    # singleton issues immediately. Only reads queued behind it can co-issue.
    r, s = replay([0, 2048, 2304, 4096, 2048 + 524288, 2048 + 512 + 524288, 16, 1],
                  mode="multiplane")
    assert r[0]["width"] == 1 and r[0]["sense"] == r[0]["accepted"]
    assert r[1]["command"] == r[2]["command"] == r[5]["command"]
    assert r[1]["width"] == 3 and r[1]["sense"] == r[0]["media"]
    assert r[3]["command"] != r[1]["command"] != r[4]["command"]
    assert r[6]["sense"] < r[0]["media"] and r[7]["sense"] < r[0]["media"]
    assert s["nand_multiplane_commands"] == 1 and s["nand_grouped_pages"] == 3
    replay([0], mode="multiplane", parallel=4, fail=True)
    replay([0], mode="invalid", fail=True)


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        tests(Path(temp))
    print("NAND read contracts passed")
