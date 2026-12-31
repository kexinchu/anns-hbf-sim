"""Verify powered image ages against physical programming and an independent deadline calculation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from hbf_retention_contract import warm_notice

PAGE = 4096
DAY = 86_400_000_000_000_000


def simulate(binary, root, args, commands, invalid=None):
    trace = root / "events"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    result = subprocess.run([binary, root / "pages", "--ftl", "0", "2", "2", "2720000",
                             "20000000", "100000000", "1", "--pool", "1", *map(str, args)],
                            text=True, input="\n".join([*commands, "QUIT", ""]), capture_output=True,
                            timeout=20, env={**env, "HBF_PAYLOAD_IMAGE": str(root/"data"), "HBF_FTL_TRACE": str(trace)})
    if invalid is not None:
        assert result.returncode and invalid in result.stderr, (result.returncode, result.stderr)
        return
    assert result.returncode == 0, result.stderr
    records = [row.split() for row in result.stdout.splitlines()]
    for item in records:
        if item[0] == "PAGE":
            address, size = map(int, item[1:3])
            assert bytes.fromhex(item[4]) == bytes([address//PAGE + 1]) * size
    return records, [line.split() for line in trace.read_text().splitlines()]


def fields(records, label):
    return [list(map(int, row[1:])) for row in records if row[0] == label]


def check(binary, root):
    # Block 0 has a zero-filled first page and user data only on page 64.
    pages = [2, 32, 64]
    (root/"pages").write_text("".join(f"{page}\n" for page in pages))
    (root/"data").write_bytes(b"".join(bytes([page+1])*PAGE for page in pages))
    history = root / "history"
    retention = ["--retention", DAY, 85000, 1040]
    age_options = [*retention, "--retention-history", history]
    history.write_text(f"0 {DAY-1}\n32 {DAY-1_000_000_000}\n")
    rows, trace = simulate(binary, root, age_options,
                           ["RET", "WAIT 0", "RET", "DRAIN", "WAIT 999999999", "DRAIN", "RET"])
    assert fields(trace, "RET-DUE") == [[0, 0, 1], [32, 1, 1_000_000_000]]
    assert fields(rows, "RET") == [[0,0,0,0], [1,0,0,0], [2,2,0,0]]
    assert len(fields(trace, "COMMIT")) == 2
    remaining = 1_000_000_000
    history.write_text(f"0 {DAY-remaining}\n32 {DAY-remaining}\n")
    hot_due = warm_notice(0, remaining, 95000)
    rows, trace = simulate(binary, root, age_options, [
        "TEMP 0 1 95000", f"WAIT {hot_due-2}", "RET", "WAIT 0", "RET",
        f"WAIT {remaining-hot_due-1}", "DRAIN"])
    assert fields(trace, "RET-DUE") == [[32,1,hot_due], [0,0,remaining]]
    assert fields(rows, "RET")[:2] == [[0,0,0,0], [1,0,0,0]]
    history.write_text(f"0 {DAY+95000}\n")
    rows, trace = simulate(binary, root, [*age_options, "--retention-lead", "100000"],
                           ["RET", f"READ rolling 1 {64*PAGE} 64", "DRAIN", "RET-LATE"])
    assert fields(rows, "RET") == [[1,0,0,0]] and fields(trace, "RET-DUE") == [[0,0,0]]
    commit = fields(trace, "COMMIT")[0][2]
    assert fields(rows, "RET-LATE") == [[1,1,commit+95000]]
    assert next(int(r[3]) for r in rows if r[0]=="PAGE") > commit

    life = 5_000_000_000
    observations = {}
    for label, extra in (("fresh", []), ("installed", ["--retention-from-program"])):
        _, trace = simulate(binary, root, ["--retention",life,85000,1040,*extra], [f"WAIT {life-1}", "DRAIN"])
        due = {block: tick for block, _, tick in fields(trace, "RET-DUE")}
        assert set(due) == {0,2,32}
        if extra:
            epochs = dict(fields(trace, "IMAGE-PROGRAM"))
            initial = fields(trace, "IMAGE-AGE")
            assert set(epochs) == {0,2,32} and len(initial) == 3
            for block, origin, age in initial:
                assert age == origin-epochs[block] and due[block] == life-age
            assert due[0] < due[2] < due[32] < life
        else:
            assert set(due.values()) == {life}
        observations[label] = due
    long_idle = 1_000_000_000_000_000
    profile = root/"thermal"
    profile.write_text(f"layers 2 ambient_mC 85000 capacity_nJ_per_K 1000 vertical_uW_per_K 1000 "
                       f"sink_uW_per_K 1000 sample_ps {long_idle} sense_pJ 1000 program_pJ 0 erase_pJ 0 "
                       "lane_layers 0 1 0 1 layer_power_uW 0 0\n")
    thermal = ["--thermal-profile",profile, "--thermal-io",80000,85000,95000,105000,100000,200000000]
    commands = ["READ rolling 2 8192 64 131072 64", f"WAIT {long_idle}", "READ rolling 1 262144 64",
                "DRAIN", "THERM-IO", "THERM 0", "THERM 1"]
    therm_only, raw = simulate(binary, root, thermal, commands)
    coupled, both = simulate(binary, root, [*thermal, *retention], commands)
    assert therm_only == coupled and raw == both
    assert any(r[0:2] == ["THERM-IO", "Light"] for r in therm_only)
    assert len([r for r in raw if r[0:2] == ["NAND","sense-issue"]]) == 3
    for bad, message in (("0 12\n0 14\n","duplicate"), ("64 12\n","unknown"),
                         ("3 12\n","unknown"), ("0 12 16\n","expects"), ("0\n","expects"),
                         ("0 -1\n","invalid")):
        history.write_text(bad)
        simulate(binary, root, age_options, [], message)
    simulate(binary, root, ["--retention-history", history], [], "requires --retention")
    simulate(binary, root, [*age_options, "--retention-from-program"], [], "invalid FTL option")
    return dict(sparse_snapshot_notice_ps=[1,1_000_000_000], hot_die_notice_ps=hot_due, initial_overdue_ps=95000,
                copy_commit_ps=commit, worst_equivalent_overrun_ps=commit+95000,
                first_program_reconstruction=observations, thermal_only_matches_coupled=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result=check(args.server.resolve(),Path(tmp))
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
