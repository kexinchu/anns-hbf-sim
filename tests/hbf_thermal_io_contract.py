"""End-to-end page admission, hysteresis, and payload checks on a known RC node."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


PAGE = 4096
GRID = 1_000_000          # 1 us
TAU = 1_000_000_000       # 1000 nJ/K / 1000 uW/K = 1 ms
GAP = 50_000_000          # 50 us minimum light-mode page gap


def tagged(rows, tag):
    return [row[1:] for row in rows if row[0] == tag]


def run(server, root, name, ambient, commands, *, pulse=0, power=0, threshold=0,
        timeout_ps=2_000_000_000, error=None, two_layers=False, grid_ps=GRID):
    case = root / name
    case.mkdir()
    pages = [0, 1] if two_layers else [0, 32]  # two separate channels or one block
    image, data, profile, trace = [case / n for n in ("pages", "data", "thermal", "events")]
    contents = {p: hashlib.shake_256(str(p).encode()).digest(PAGE) for p in pages}
    image.write_text("".join(f"{p}\n" for p in pages))
    data.write_bytes(b"".join(contents.values()))
    layers = 2 if two_layers else 1
    lanes = "0 1" if two_layers else "0 0"
    powers = f"{power} 0" if two_layers else str(power)
    profile.write_text(f"layers {layers} ambient_mC {ambient} capacity_nJ_per_K 1000 "
                       f"vertical_uW_per_K 1000 sink_uW_per_K 1000 sample_ps {grid_ps} "
                       f"sense_pJ {pulse} program_pJ 0 erase_pJ 0 lane_layers {lanes} layer_power_uW {powers}\n")
    cmd = [str(server), str(image), "--ftl", str(threshold), "1", "1", "4000000", "20000000",
           "100000000", "1", "--pool", "1", "--retention", "86400000000000000", "85000", "0",
           "--thermal-profile", str(profile), "--thermal-io", "80000", "85000", "95000", "105000",
           str(GAP), str(timeout_ps)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    run = subprocess.run(cmd, input="\n".join([*commands, "QUIT", ""]), text=True,
                         env={**env, "HBF_FTL_TRACE": str(trace), "HBF_PAYLOAD_IMAGE": str(data)},
                         capture_output=True, timeout=20)
    if error is None:
        assert run.returncode == 0, run.stderr
    else:
        assert run.returncode != 0 and error in run.stderr, run.stderr
    rows = [line.split() for line in run.stdout.splitlines()]
    events = [line.split() for line in trace.read_text().splitlines()]
    for address, size, _, returned in tagged(rows, "PAGE"):
        page, offset = divmod(int(address), PAGE)
        assert bytes.fromhex(returned) == contents[page][offset:offset + int(size)]
    return rows, events


def ledger(rows, events):
    # IO-ADMIT tick FG|COPY ID bytes mode wait
    admits = tagged(events, "IO-ADMIT")
    mode, live, latched, fg, copies, delayed, total, maximum, pending = tagged(rows, "THERM-IO")[-1]
    waits = [int(r[5]) for r in admits]
    expected = (sum(r[1] == "FG" for r in admits), sum(r[1] == "COPY" for r in admits),
                sum(wait > 0 for wait in waits), sum(waits), max(waits, default=0), 0)
    assert tuple(map(int, (fg, copies, delayed, total, maximum, pending))) == expected
    assert all(r[4] in {"Normal", "Light"} for r in admits)
    assert len({r[2] for r in admits}) == len(admits)
    return mode, int(live), int(latched), admits


def constant(server, root):
    result = {}
    cmds = ["THERM-IO", f"READ rolling 2 0 64 {32 * PAGE} 64", "DRAIN", "FTL", "MAP 0",
            "READ rolling 1 128 64", "DRAIN", "THERM-IO"]
    for label, ambient in (("Normal", 75000), ("Light", 85000)):
        rows, events = run(server, root, label, ambient, cmds, threshold=2)
        mode, live, sticky, admits = ledger(rows, events)
        assert (mode, live, sticky) == (label, 0, 0) and tagged(rows, "THERM-IO")[0][0] == label
        assert len(tagged(rows, "PAGE")) == 3 and tagged(rows, "FTL")[0][:4] == ["1", "2", "2", "1"]
        assert tagged(rows, "MAP")[0][1] == "1"
        assert [int(r[3]) for r in admits if r[1] == "FG"] == [64, 64, 64]
        assert [int(r[3]) for r in admits if r[1] == "COPY"] == [PAGE] * 4
        assert all(r[4] == label for r in admits)
        times = [int(r[0]) for r in admits]
        if label == "Light":
            assert times[1] == times[0] + GAP
            assert all(b - a >= GAP for a, b in zip(times, times[1:]))
            assert any(r[1] == "COPY" and int(r[5]) > 0 for r in admits)
        else:
            assert times[0] == times[1] and all(int(r[5]) == 0 for r in admits)
        result[label] = dict(admit_ps=times, waits_ps=[int(r[5]) for r in admits])
    return result


def pulse_and_recovery(server, root):
    cmds = ["READ rolling 1 0 64", "THERM-IO", "READ rolling 1 64 64",
            "THERM-IO", f"WAIT {2 * TAU}", "THERM-IO"]
    rows, events = run(server, root, "pulse", 75000, cmds, pulse=24_000_000)
    mode, live, sticky, admits = ledger(rows, events)
    states = tagged(rows, "THERM-IO")
    assert [r[:3] for r in states] == [["Severe", "1", "1"], ["Light", "0", "1"], ["Normal", "0", "1"]]
    assert (mode, live, sticky) == ("Normal", 0, 1)
    assert [r[1] for r in tagged(rows, "READ")] == ["1", "0"] and len(tagged(rows, "PAGE")) == 2
    issue, = [int(row[2]) for row in events if row[:2] == ["NAND", "sense-issue"]]
    # One +24 K impulse on a 75 C idle boundary. Solve T=85/80 C on the
    # falling edge, then round upward to the sampling grid.
    def crossing(target_rise):
        return GRID * math.ceil((issue + TAU * math.log(24 / target_rise)) / GRID)
    transitions = [(int(t), a, b) for t, a, b, _ in tagged(events, "THERM-MODE")]
    expected = [(GRID * (issue // GRID + 1), "Normal", "Severe"),
                (crossing(10), "Severe", "Light"), (crossing(5), "Light", "Normal")]
    assert transitions == expected, (transitions, expected)
    assert (admits[1][4], int(admits[1][0])) == ("Light", crossing(10))
    assert int(admits[1][5]) > 0
    first_done = int(tagged(rows, "PAGE")[0][2])
    required_wait = crossing(10) - first_done
    # The same queued read succeeds when its host timeout coincides with
    # the cooling sample. One ps less must time out with only the first
    # already-admitted read returned to the caller.
    for shift in (0, -1):
        timed, log = run(server, root, f"pulse-timeout-{shift}", 75000, cmds,
                         pulse=24_000_000, timeout_ps=required_wait + shift,
                         error="thermal admission timeout" if shift else None)
        count = 1 if shift else 2
        assert len(tagged(timed, "PAGE")) == len(tagged(log, "IO-ADMIT")) == count
    return dict(impulse_ps=issue, crossings=transitions, cache_hit_admit_ps=int(admits[1][0]),
                first_request_done_ps=first_done, timeout_at_recovery_ps=required_wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root, server = Path(tmp), args.server.resolve()
        result = dict(constant=constant(server, root), pulse=pulse_and_recovery(server, root))
        cmds = ["WAIT 100000000", "THERM-IO", "READ rolling 1 0 64"]
        rows, events = run(server, root, "timeout", 96000, cmds,
                           timeout_ps=25_000_000, error="thermal admission timeout")
        assert tagged(rows, "THERM-IO")[-1][:3] == ["Severe", "1", "1"]
        assert not tagged(events, "IO-ADMIT") and not tagged(rows, "PAGE")

        # The upper die heats locally, while the other channel remains cool.
        # A single-stack maximum-temperature sensor must block a new demand
        # for the cool die too. The upper die is still hot at this short timeout.
        cmds = ["READ rolling 1 4096 64", "THERM 0", "THERM 1", "THERM-IO", "READ rolling 1 0 64"]
        rows, events = run(server, root, "upper-hot", 75000, cmds, pulse=24_000_000,
                           timeout_ps=25_000_000, error="thermal admission timeout", two_layers=True)
        cool, hot = [float(r[2]) for r in tagged(rows, "THERM")]
        assert cool < 80000 and hot >= 95000 and (cool + hot) / 2 < 95000
        assert tagged(rows, "THERM-IO")[-1][:3] == ["Severe", "1", "1"]
        assert len(tagged(events, "IO-ADMIT")) == 1 and len(tagged(rows, "PAGE")) == 1
        result["blocked_cool_channel_at_layer_temperatures_mc"] = [cool, hot]

        # Heat toward 115 C with no host I/O pending. At 3 ms the sensor
        # has crossed all three heat-up thresholds, including shutdown.
        rows, events = run(server, root, "shutdown", 75000, ["WAIT 3000000000", "THERM-IO",
                           "READ rolling 1 0 64"], power=40000, error="thermal shutdown")
        assert tagged(rows, "THERM-IO")[-1][:3] == ["Shutdown", "1", "1"]
        assert not tagged(events, "IO-ADMIT") and not tagged(rows, "PAGE")
        measured = [(int(t), target) for t, _, target, _ in tagged(events, "THERM-MODE")]
        expected = [(GRID * math.ceil(TAU / GRID * math.log(40 / (115 - temp))), target)
                    for temp, target in ((85, "Light"), (95, "Severe"), (105, "Shutdown"))]
        assert measured == expected, (measured, expected)
        result["shutdown_crossings"] = measured
    print("PASS thermal page admission, copy pacing, severe cooldown, timeout and shutdown")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
