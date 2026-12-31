"""Compare dependent page reads on a single thermal node in two real engines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CAPACITY_NJ_K = {"normal": 10000, "light": 70, "severe": 15, "shutdown": 9}
COOLDOWN_NS = 5_000_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flashlab(cap, output):
    import hbfsim
    from hbfsim_client import SimulationSessionError, Transaction

    options = {"hbf-stacks": 1, "hbf-channels": 2, "hbf-speed-grade": 1,
               "hbf-thermal-ambient-c": 79, "hbf-thermal-static-power-w": 0,
               "hbf-thermal-resistance-c-per-w": 10000, "hbf-thermal-capacitance-j-per-c": cap * 1e-9,
               "hbf-thermal-throttle-power-w": .0006}
    txs = [Transaction(id=f"r{i}", target="HBF_LOGICAL", op="R", addr=i * 4096, bytes=4096,
                       issue_ns=0, dependencies=(f"r{i - 1}",) if i else ()) for i in range(4)]
    try:
        with hbfsim.open_session("4hbm-4hbf", options=options, out_dir=output,
                                 initial_hbf_logical_pages=4) as session:
            burst = session.run(txs, completions=True)
            session.run([Transaction(id="cool", target="BARRIER", op=None, addr=0, bytes=0,
                                     issue_ns=COOLDOWN_NS)])
    except SimulationSessionError as e:
        if "HBF thermal shutdown:" not in str(e):
            raise
        return {"shutdown": str(e)}
    counters = burst.receipt["device_delta"]["hbf"]
    state = session.final_device_totals["hbf"]["state"]
    return {"read_completions_ns": [c.finish_ns for c in burst.completions],
            "device": {k: v for k, v in counters.items() if k.startswith("thermal_")},
            "state_after_cooldown": {k: v for k, v in state.items() if k.startswith("thermal_")}}


def local(binary, cap, root, gated=False):
    pages = root / "pages"
    pages.write_text("0\n1\n2\n3\n")
    profile = root / "thermal"
    profile.write_text(f"layers 1 ambient_mC 79000 capacity_nJ_per_K {cap} "
                       "vertical_uW_per_K 100 sink_uW_per_K 100 sample_ps 100000 "
                       "sense_pJ 262144 program_pJ 0 erase_pJ 0 lane_layers 0 0 layer_power_uW 0\n")
    commands = ["THERM 0"]
    for i in range(4):
        commands.extend([f"READ rolling 1 {i * 4096} 4096", "THERM 0"])
    commands.extend([f"WAIT {COOLDOWN_NS * 1000 - 1}", "THERM 0"])
    cmd = [str(binary), str(pages), "--ftl", "0", "1", "1", "4000000", "75000000",
           "2000000000", "1", "--retention", "86400000000000000", "85000", "1040",
           "--thermal-profile", str(profile)]
    if gated:
        # 262144 pJ / 0.0006 W rounded up to ps, only for a 4 KiB cold read.
        cmd += ["--thermal-io", "80000", "85000", "95000", "105000", "436906667", "5000000000"]
        commands.append("THERM-IO")
    trace = root / "io.trace"
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    run = subprocess.run(cmd, input="\n".join(commands + ["QUIT", ""]), text=True, capture_output=True,
                         timeout=20, env={**env, "HBF_FTL_TRACE": str(trace)})
    rows = [line.split() for line in run.stdout.splitlines()]
    reads = [r for r in rows if r[0] == "PAGE"]
    if gated and cap == CAPACITY_NJ_K["shutdown"]:
        assert run.returncode != 0 and "thermal shutdown" in run.stderr and not reads
        return {"shutdown": run.stderr.strip(), "read_completions_ns": []}
    assert run.returncode == 0, run.stderr
    assert [int(r[1]) for r in reads] == [i * 4096 for i in range(4)]
    assert all(int(r[2]) == 4096 for r in reads)
    temps = [r for r in rows if r[0] == "THERM"]
    assert [int(r[4]) for r in temps] == [0, 1, 2, 3, 4, 4]
    result = {"read_completions_ns": [int(r[3]) / 1000 for r in reads],
              "temperatures_c_at_start_after_reads_after_cooldown": [float(r[3]) / 1000 for r in temps],
              "temperature_sample_ps": [int(r[2]) for r in temps]}
    if gated:
        result["status_after_cooldown"] = next(r[1:] for r in rows if r[0] == "THERM-IO")
        events = [line.split() for line in trace.read_text().splitlines()]
        result["mode_transitions"] = [r[1:] for r in events if r[0] == "THERM-MODE"]
        result["admissions"] = [r[1:] for r in events if r[0] == "IO-ADMIT"]
        assert all(r[4] in ("Normal", "Light") for r in result["admissions"])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("flashlab_source", type=Path)
    cli.add_argument("rolling_server", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--gated-server", type=Path)
    args = cli.parse_args()
    donor = args.flashlab_source.resolve()
    sys.path.insert(0, str(donor))
    profiles = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode, cap in CAPACITY_NJ_K.items():
            profiles[mode] = {"capacity_nj_k": cap, "flashlab": flashlab(cap, root / mode),
                              "rolling": local(args.rolling_server.resolve(), cap, root)}
            if args.gated_server:
                profiles[mode]["rolling_gated"] = local(args.gated_server.resolve(), cap, root, gated=True)
    assert profiles["normal"]["flashlab"]["device"]["thermal_throttled_media_ops"] == 0
    assert profiles["light"]["flashlab"]["device"]["thermal_throttled_media_ops"] == 2
    severe = profiles["severe"]["flashlab"]
    assert severe["device"]["thermal_severe_engagements"] == 4
    assert severe["state_after_cooldown"]["thermal_severe_stacks"] == 0
    assert severe["state_after_cooldown"]["thermal_throttled_stacks"] == 0
    assert severe["state_after_cooldown"]["thermal_cattrip_stacks"] == 1
    assert "shutdown" in profiles["shutdown"]["flashlab"]
    assert all(v["rolling"]["read_completions_ns"] == profiles["normal"]["rolling"]["read_completions_ns"]
               for v in profiles.values())
    assert profiles["severe"]["rolling"]["temperatures_c_at_start_after_reads_after_cooldown"][1] > 95
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"flashlab_binary_sha256": sha(donor / "build/hbfsim"),
              "rolling_binary_sha256": sha(args.rolling_server), "profiles": profiles}
    if args.gated_server:
        assert profiles["normal"]["rolling"]["read_completions_ns"] == profiles["normal"]["rolling_gated"]["read_completions_ns"]
        assert profiles["severe"]["rolling_gated"]["status_after_cooldown"][:3] == ["Normal", "0", "1"]
        report["gated_binary_sha256"] = sha(args.gated_server)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
