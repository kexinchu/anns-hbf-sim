"""Check atomic host relocation and failure isolation after a channel-local capacity retirement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
STRIDE = 64
PAGES = (0, 1, 2, 32, 128)
# Pages 0 and 128 are in one source block, with an unlisted zero page between them.
# 2 shares its die, 32 shares its host channel, and 1 is on another channel.
DATA = {p: hashlib.shake_256(f"retirement/{p}".encode()).digest(PAGE) for p in PAGES}


def run(server, root, pool, faults, threshold=0, legacy=False, query_retired=True):
    root.mkdir()
    image, backing, trace = [root / name for name in ("pages", "data", "trace")]
    image.write_text("".join(f"{p}\n" for p in PAGES))
    backing.write_bytes(b"".join(DATA.values()))
    argv = [server, image, "--ftl", str(threshold), "2", "1", "2720000",
            "20000000", "100000000", "--cecc-at", "0", "1", "--device-spares-per-bank", "0"]
    if pool:
        argv += ["--pool", str(pool)]
    if faults:
        argv += ["--program-fault", "128", "unusable", str(faults)]
    if threshold:
        argv.append("--disturb-headroom")
    ops = ["READ rolling 1 0 64",
           f"OFFER 91 3 {PAGE*2+64} 128 {PAGE*32+64} 128 {PAGE+64} 128",
           f"OFFER 92 1 {PAGE*128+64} 128", *(["POLL NEXT"]*4), "DRAIN",
           "MAP 0", "MEDIA-MAP 128", "CECC", "RECOVERY", "RD-PHYS", "MAINT", "FTL"]
    if pool:
        ops.append("POOL")
    ops += ["READ bank 5 " + " ".join(f"{p*PAGE} {PAGE}" for p in PAGES), "DRAIN", "FTL"]
    if query_retired:
        ops.append("RETIRED-SLOTS")
    ops.append("QUIT")
    result = subprocess.run(argv, input="\n".join(ops)+"\n", text=True, capture_output=True,
                            timeout=45, env={**{k:v for k,v in os.environ.items() if not k.startswith("HBF_")},
                                            "HBF_PAYLOAD_IMAGE":str(backing), "HBF_FTL_TRACE":str(trace)})
    rows = [s.split() for s in result.stdout.splitlines()]
    events = [s.split() for s in trace.read_text().splitlines()]
    def values(entries, key):
        return [list(map(int, e[1:])) for e in entries if e[0] == key]
    failures = values(events, "PROGRAM-FAIL")
    commits = values(events, "COMMIT")
    verifications, errors = [], []
    for row in rows:
        if row[0] not in ("PAGE", "PAGE-ERROR", "ASYNC-PAGE", "ASYNC-PAGE-ERROR"):
            continue
        pos = 1 + row[0].startswith("ASYNC-")
        address, length, ready = map(int, row[pos:pos+3])
        page, offset = divmod(address, PAGE)
        if row[0].endswith("ERROR"):
            errors.append((page, row[-1]))
        else:
            assert bytes.fromhex(row[-1]) == DATA[page][offset:offset+length]
            verifications.append((page, length, ready))
    if legacy:
        assert result.returncode == 1 and result.stderr.strip() == "HBF request failed: WriteStatus:8"
        assert len(failures) == 1 and not commits and not values(rows, "DRAIN")
        return dict(error=result.stderr.strip(), failed_program=failures[0], committed=0,
                    verified_bytes=sum(n for _, n, _ in verifications))
    assert result.returncode == 0, result.stderr
    retires = values(events, "RETIRE-SLOT")
    reports = values(events, "RETIRE-REPORT")
    slots = [r[2] for r in retires]
    assert len(retires) == faults
    if query_retired:
        assert values(rows, "RETIRED-SLOTS") == [[len(slots), *sorted(slots)]]
    assert len(set(slots)) == len(slots)
    for (p, slot, failed_at), report, (first, offset, retired, ack_at) in zip(failures, reports, retires, strict=True):
        reported, command, status, granularity, delivered = report
        assert (first, offset, p, slot, reported) == (0, 128, 128, retired, retired)
        assert command > 0 and (status, granularity) == (8, 1) and failed_at < delivered <= ack_at
        for e in events:
            if e[0] != "NAND" or int(e[2]) <= ack_at:
                continue
            ch, die, bank, block, _ = map(int, e[4:])
            assert ((block*256*32 + die*16 + bank)*2 + ch) != retired
    if retires:
        assert all(any(p==other and t < retires[0][-1] for p, _, t in verifications) for other in (1, 32))
    # All three independent addresses return both before/after servicing the fault.
    assert all([n for p, n, _ in verifications if p == other] == [128, PAGE] for other in (1, 2, 32))
    unavailable = threshold == 4 or (faults and pool <= faults)
    mapping = values(rows, "MAP")[0]
    physical = values(rows, "MEDIA-MAP")[0]
    assert mapping[1] == physical[1] == int(not unavailable) and physical[-1] == 2
    assert values(rows, "FTL")[-1][-1] == 0 and len(values(rows, "DRAIN")) == 2
    assert len(verifications) + len(errors) == 10
    if pool:
        live, free, busy, provisioned, *_ = values(rows, "POOL")[0]
        assert (live, busy, provisioned) == (4, 0, 4*pool) and free + faults == provisioned
    if unavailable:
        reason = "RefreshReadLimit" if threshold == 4 else "RefreshSpareExhausted"
        assert sorted(errors) == [(0, reason), (128, reason), (128, reason)]
        assert not commits and mapping[2:] == [0,0,0,0,0]
    else:
        assert not errors and len(commits) == 1 and commits[0][:2] == [0,1]
        attempts = values(events, "START")
        assert len(attempts) == faults+1
        for i, start in enumerate(attempts):
            end = retires[i][-1] if i < faults else commits[0][-1]
            # The ordinary media path must program all three prefix pages on
            # each new destination. A retry cannot skip the zero-filled gap.
            writes = [int(e[-1]) for e in events if e[:2] == ["NAND", "program-issue"]
                      and start[-1] <= int(e[2]) < end]
            assert writes == [0,1,2]
        assert values(rows, "MAINT")[0] == [1, commits[0][-1] - attempts[0][-1]]
    ledger = values(rows, "RD-PHYS")[0]
    if threshold:
        assert ledger[3] <= threshold and ledger[-1] == 0
    return dict(retirements=retires, wire_reports=reports, commits=commits, generation=mapping[1],
                maintenance=values(rows, "MAINT")[0], ftl=values(rows, "FTL")[0], independent_completion_ps={
        str(other):[t for p, _, t in verifications if p == other] for other in (1,2,32)},
        errors=errors, verified_bytes=sum(n for _, n, _ in verifications), physical_read_ledger=ledger)


def exhausted_lane(server, root):
    """A second source on a degraded die can read until its own refresh is due."""
    root.mkdir()
    for name, data in (("pages", "".join(f"{p}\n" for p in PAGES).encode()),
                       ("payload", b"".join(DATA.values()))):
        (root/name).write_bytes(data)
    command = [server, root/"pages", "--ftl", "1", "2", "1", "2720000", "20000000", "100000000",
               "--pool", "1", "--program-fault", "128", "unusable", "1",
               "--retention", "86400000000000000", "85000", "0"]
    mixed = "READ bank 3 " + " ".join(f"{PAGE*p} 128" for p in (2,32,1))
    script = ["READ rolling 1 0 64", "DRAIN", mixed, "DRAIN",
              *[f"MAP {p}" for p in (0,2,32,1)], "RETIRED-SLOTS", "POOL", mixed, "DRAIN", "QUIT"]
    env = {k:v for k,v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_PAYLOAD_IMAGE=str(root/"payload"), HBF_FTL_TRACE=str(root/"trace"))
    proc = subprocess.run(command, input="\n".join(script)+"\n", text=True, capture_output=True,
                          timeout=30, env=env)
    assert proc.returncode == 0, proc.stderr
    maps, reads, errors = {}, [], []
    for row in (s.split() for s in proc.stdout.splitlines()):
        if row[0] == "MAP":
            maps[int(row[1])] = int(row[2])
        if row[0] == "PAGE":
            p, off = divmod(int(row[1]), PAGE)
            assert bytes.fromhex(row[-1]) == DATA[p][off:off+int(row[2])]
            reads.append(p)
        if row[0] == "PAGE-ERROR":
            errors.append([int(row[1])//PAGE, row[-1]])
        if row[0] == "POOL":
            assert list(map(int,row[1:5])) == [4,3,0,4]
    assert maps == {0:0,2:0,32:1,1:1}
    assert sorted(reads) == [0,1,1,2,32,32] and errors == [[2, "RefreshSpareExhausted"]]
    commits = [row for ln in (root/"trace").read_text().splitlines()
               if (row:=ln.split())[0] == "COMMIT"]
    assert {int(row[1]) for row in commits} == {1,32}
    return dict(generations_after_first_wave=maps, successful_page_ids=reads,
                failed_requests=errors, committed_logical_blocks=[int(row[1]) for row in commits])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("server", type=Path)
    ap.add_argument("--before", type=Path)
    ap.add_argument("--result", type=Path)
    args = ap.parse_args()
    server = args.server.resolve()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(server_sha256=digest(server), cases={})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, pool, faults, threshold in [
            ("no_fault",2,0,0), ("one_retired",2,1,0), ("two_retired",3,2,0),
            ("pool_exhausted",1,1,0), ("dedicated_exhausted",0,1,0),
            ("hard_disturb_limit",2,1,4), ("hard_disturb_replay",2,1,8)]:
            report["cases"][name] = run(server, root/name, pool, faults, threshold)
        report["cases"]["exhausted_lane_followup"] = exhausted_lane(server, root/"followup")
        if args.before:
            before = args.before.resolve()
            report["before_sha256"] = digest(before)
            report["before"] = run(before, root/"before", 2, 1, legacy=True)
            control = run(before, root/"before-control", 2, 0, query_retired=False)
            assert control == report["cases"]["no_fault"]
            report["before_no_fault_matches_after"] = True
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(report, indent=2)+"\n")
    print("Checked local retirement, remaining host spares, sparse prefix copies, independent traffic and hard disturb bounds.")


if __name__ == "__main__":
    main()
