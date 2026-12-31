"""Whole request, spare-block and disturb invariants for failed physical reads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
PAGES = (0, 1, 2, 64, 128)


def scenario(root, server, name, commands, options, threshold=0):
    path = root / name
    path.mkdir()
    image, data, trace = (path / key for key in ("pages", "payload", "events"))
    expected = {p: hashlib.shake_256(f"read-error-page-{p}".encode()).digest(PAGE) for p in PAGES}
    image.write_text("".join(f"{page}\n" for page in PAGES))
    data.write_bytes(b"".join(expected.values()))
    argv = [str(server), str(image), "--ftl", str(threshold), "2", "1", "2720000", "20000000",
            "100000000", "--pool", "1", *options]
    commands = [*commands, "DRAIN", "READ-RECOVERY", "READ-LIMIT 0", "CECC", "RD-PHYS", "FTL", "POOL",
                "MAP 0", "MAP 2", "MEDIA-MAP 64", "QUIT"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(data))
    result = subprocess.run(argv, input="\n".join(commands) + "\n", text=True, capture_output=True,
                            env=env, timeout=30)
    assert result.returncode == 0, (name, result.stderr, result.stdout[-200:])
    pages, failures, status = [], [], {}
    for line in result.stdout.splitlines():
        f = line.split()
        if f[0] not in ("PAGE", "PAGE-ERROR", "ASYNC-PAGE", "ASYNC-PAGE-ERROR"):
            status.setdefault(f[0], []).append(list(map(int, f[1:])))
            continue
        tagged = f[0].startswith("ASYNC-")
        tag = int(f[1]) if tagged else None
        addr, size, ready = map(int, f[1+tagged:4+tagged])
        page, offset = divmod(addr, PAGE)
        assert len(f) == 5 + tagged and ready >= 0
        if f[0].endswith("ERROR"):
            assert f[-1] in ("UncorrectableRead", "ReadRetryBudgetExhausted")
            failures.append([tag, addr, size, f[-1]])
        else:
            assert bytes.fromhex(f[-1]) == expected[page][offset:offset+size]
            pages.append([tag, addr, size])
    events = [line.split() for line in trace.read_text().splitlines()]
    take = lambda tag: [f[1:] for f in events if f[0] == tag]
    faults = [list(map(int, f)) for f in take("READ-FAULT")]
    receipts = [list(map(int, f)) for f in take("READ-ERROR-HOST")]
    ledger = status["RD-PHYS"][-1]
    assert ledger[2] == sum(f[:2] == ["NAND", "sense-issue"] for f in events)
    assert status["FTL"][-1][0] == len(take("COMMIT")) and status["FTL"][-1][-1] == 0
    assert status["POOL"][-1][1:4] == [4, 0, 4]
    assert sum(f[5] for f in receipts) == sum(f[:2] == ["NAND","retry-sense"] for f in events)
    assert sorted((f[3], f[4], f[5]) for f in faults) == sorted((r[2], r[3], r[4]) for r in receipts)
    for f in faults:
        assert any(r[1] % PAGE == f[2] and r[2:5] == f[3:6] and r[-1] > f[-1] for r in receipts)
    held_retries = []
    for f in events:
        if f[0]=="WIRE" and f[2] in ("held","handoff") and int(f[-1]):
            held_retries.append([int(f[1]), f[2], int(f[4]), int(f[-1])])
    return dict(pages=pages, errors=failures, generated=faults, received=receipts,
                report=status["READ-RECOVERY"][-1], cecc=status["CECC"][-1], ledger=ledger,
                limits=status["READ-LIMIT"][-1], media=status["MEDIA-MAP"][-1],
                retry_handoffs=held_retries, thermal_modes=take("THERM-MODE"),
                maps=status["MAP"][-2:], reserves=take("RESERVE"), commits=take("COMMIT"),
                aborts=take("COPY-ABORT"), polls=status.get("POLL", []))


def exercise(root, server):
    result = {}
    common = ["--read-fault", "0", "1", "retry", "2"]
    for name, threshold, extra in (("strict", 8, ["--disturb-headroom"]), ("ordinary", 0, [])):
        s = scenario(root, server, name, ["READ rolling 2 0 4096 4096 128"], common + extra, threshold)
        assert sorted(s["pages"], key=lambda x: x[1]) == [[None,0,4096],[None,4096,128]] and not s["errors"]
        assert s["report"][:5] == [2,2,2,0,0]
        assert [r[2:5] for r in s["received"]] == [[0,6,3],[3,6,6]]
        if threshold:
            assert s["report"][-1] >= 2 and s["ledger"][3] <= threshold and s["ledger"][-1] == 0
        result[name] = s
    s = scenario(root, server, "exhausted", ["OFFER 17 1 192 128", "OFFER 99 1 4096 4096",
                 "POLL NEXT", "POLL NEXT", "POLL NEXT", "READ rolling 1 192 128"],
                 common + ["--read-retry-budget", "1"])
    assert s["report"][:5] == [2,2,1,0,0] and not s["commits"]
    assert s["errors"] == [[17,192,128,"ReadRetryBudgetExhausted"]]
    assert [99,4096,4096] in s["pages"] and [None,192,128] in s["pages"]
    assert sum(row[1] for row in s["polls"]) == 2
    result["exhausted"] = s
    s = scenario(root, server, "uncorrectable", ["READ rolling 2 64 64 4096 64", "DRAIN",
                 "READ rolling 1 64 64"], ["--read-fault", "0", "1", "uecc", "1"])
    assert s["errors"] == [[None,64,64,"UncorrectableRead"]]
    assert [None,4096,64] in s["pages"] and [None,64,64] in s["pages"]
    assert s["report"][:5] == [1,0,0,1,0] and len(s["commits"]) == 1 and s["cecc"] == [0,0,0]
    result["uncorrectable"] = s
    for ordinal in (1, 2):
        s = scenario(root, server, f"same_page_cecc_{ordinal}", ["READ rolling 1 0 64"],
                     ["--read-fault","0","1","retry","1","--cecc-at","0",str(ordinal)])
        assert s["pages"] == [[None,0,64]] and s["cecc"] == [ordinal-1]*3
        result[f"same_page_cecc_{ordinal}"] = s
    s = scenario(root, server, "matched_headroom", ["READ rolling 1 0 4096"],
                 ["--disturb-headroom","--read-recovery-headroom","4"], 8)
    assert s["limits"] == result["strict"]["limits"] == [8,1,4,1]
    assert s["ledger"][3] <= 8 and not s["generated"]
    result["matched_headroom"] = s
    s = scenario(root, server, "hidden_retry", ["READ rolling 1 0 64", "DRAIN", "READ rolling 1 262336 128"],
                 ["--cecc-at","0","1","--program-fault","64","unusable","1",
                  "--device-spares-per-bank","1","--read-fault","64","2","retry","1"])
    page, generation, ch, die, bank, raw_block, row = s["media"]
    assert (page,generation,row)==(64,1,1) and raw_block!=s["maps"][0][5]
    assert s["generated"][0][1] == (raw_block*256*32 + die*16 + bank)*2+ch
    assert s["pages"][-1]==[None,262336,128] and s["report"][:5]==[1,1,1,0,0]
    result["hidden_retry"] = s
    profile=root/"wire-heat"
    profile.write_text("layers 1 ambient_mC 75000 capacity_nJ_per_K 1000 vertical_uW_per_K 1000 "
                       "sink_uW_per_K 10000 sample_ps 10000 sense_pJ 24000000 program_pJ 0 "
                       "erase_pJ 0 lane_layers 0 0 0 0 layer_power_uW 0\n")
    s=scenario(root,server,"thermal_retry",["READ rolling 1 0 64"],["--read-fault","0","1","retry","1",
               "--retention","86400000000000000","85000","0","--thermal-profile",str(profile),
               "--thermal-io","80000","85000","95000","130000","50000","400000000"])
    held, handed = s["retry_handoffs"]
    assert held[1:] == ["held", handed[2], 3] and handed[1] == "handoff" and handed[-1]==3
    severe=next(int(t[0]) for t in s["thermal_modes"] if t[2]=="Severe")
    cool=next(int(t[0]) for t in s["thermal_modes"] if t[1]=="Severe")
    assert severe<=held[0]<cool<=handed[0] and s["pages"]==[[None,0,64]]
    result["thermal_retry"]=s

    for kind, expected in (("uecc", "UncorrectableRead"), ("retry", "ReadRetryBudgetExhausted")):
        # Copy page 0 was already programmed before the source's second page
        # failed. A different logical block on the same die reuses this spare.
        s = scenario(root, server, "abort_"+kind, ["READ rolling 1 0 64", "DRAIN",
                     "READ rolling 2 262144 64 8192 64", "DRAIN", "READ rolling 1 8192 128"],
                     ["--read-fault", "64", "1", kind, "1", "--read-retry-budget", "0"], 1)
        assert s["errors"] == [[None,262144,64,expected]] and s["report"][4] == 1
        assert s["maps"][0][1] == 0 and s["maps"][1][1] >= 1
        assert s["aborts"][0][:2] == ["0","64"] and s["aborts"][0][4] == expected
        assert s["reserves"][0][2] == s["reserves"][1][2] and all(c[0] == "2" for c in s["commits"])
        assert [None,8192,128] in s["pages"]
        result["abort_"+kind] = s
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        report = exercise(Path(directory), args.server.resolve())
    if args.result:
        args.result.parent.mkdir(exist_ok=True, parents=True)
        args.result.write_text(json.dumps(report, indent=2) + "\n")
    print("Checked retry stages, independent failed requests, physical sense headroom and failed refresh publication.")
