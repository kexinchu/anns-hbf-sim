"""T226 verify the full P0-D result directory, including its external evidence."""
from pathlib import Path
import argparse
import json
from ledger_review import (INPUT, N, ROOT, SHA_FEES, SHA_SQ, baseline,
                            inspect_window, paired, read, sha, verified)

MATRIX = {f"p{p}-t{tr}": ("independent", p, tr)
          for p in (1, 2, 4, 8) for tr in (2, 3, 4)}
MATRIX.update({"multi-t2": ("multiplane", 8, 2), "legacy-t2": ("legacy", 8, 2),
               "conservative-t2": ("conservative", 8, 2)})
OUTPUTS = ("ack.u32", "bells.csv", "stats.json", "groups.csv")


def media(m, mode, width, tr, busiest):
    """Check work conservation and independent resource bounds."""
    if mode == "legacy":
        assert "nand_mode" not in m
        return {}
    assert (m["parallel"], m["issue_ps"], m["sink_ticks"], m["loss_permille"]) == (
        width, 1000, 4096, 1000)
    hold = width == 1 or mode == "conservative"
    assert m["nand_mode"] == mode and m["nand_drained"]
    assert m["nand_release"] == ("core_return" if hold else "sense")
    assert m["nand_latch_hits"] == m["nand_latch_joins"] == 0
    # Every physical lane sees > 2 distinct pages. Every later cold fill evicts.
    assert m["nand_latch_evictions"] == N - 2048*2
    assert m["nand_core_transfers"] == N
    cmds, grouped, pages, largest = (m["nand_" + k] for k in
                                    ("commands", "multiplane_commands", "grouped_pages", "max_group"))
    assert cmds - grouped + pages == N and 0 <= grouped <= cmds <= N
    assert m["nand_command_ps"] == cmds*tr*1_000_000
    assert m["nand_plane_sense_ps"] == N*tr*1_000_000
    peak, die, latches = (m["nand_peak_" + k] for k in ("sensing", "die_sensing", "latches"))
    assert 1 <= die <= 4*width and die <= peak <= 64*die
    assert peak <= m["peak_arb"] <= 256*width
    assert peak <= latches <= min(4096, 16*m["peak_port"])
    assert m["wall_ticks"] * peak >= 3*m["nand_plane_sense_ps"]
    hold_ps = tr*1_000_000 + (34_000 if hold else 0)
    assert m["wall_ticks"] >= 3*busiest[256*width]*hold_ps
    if mode == "multiplane":
        assert 2 <= largest == die <= 32 and 0 < grouped
        assert 2*grouped <= pages <= largest*grouped
        # One in-flight command per die, one independent die per 4 public banks.
        assert m["wall_ticks"]*64 >= 3*m["nand_command_ps"]
    else:
        assert cmds == N and grouped == pages == 0 and largest == 1
    return dict(commands=cmds, multiplane=grouped, grouped_pages=pages, max_group=largest,
                peak_sensing=peak, peak_die=die, peak_latches=latches,
                avg_sensing=3*m["nand_plane_sense_ps"]/m["wall_ticks"])


def verify_args(path, mode, width, tr, rep):
    receipt = read(path / "receipt.json")
    assert receipt["returncode"] == 0 and receipt["started"] < receipt["finished"]
    argv = receipt["command"]
    assert Path(argv[0]) == path.parent / "anns_sg3_replay"
    assert argv[-6:] == ["--gpu-sq", str(path.parent / "input"), str(rep), str(tr),
                         str(int(width == 1)), str(path)], (path, argv)
    opts = ["--limits", str(width), "1000", "4096", "1000"]
    if mode == "legacy":
        assert argv[1:-6] in ([], opts)
    else:
        assert argv[1:-6] == ["--nand", mode, *opts]
    assert set(receipt["outputs"]) == {str(path / f) for f in (*OUTPUTS, "console.log")}
    assert (path / "console.log").stat().st_size == 0
    for file in (*OUTPUTS, "console.log"):
        verified(path / file, receipt["outputs"][str(path / file)])


def verify_run(run):
    old, costs = baseline()
    raw = run / "raw"
    manifest = read(run / "run.json")
    assert manifest["status"] == "completed" and manifest["exit_code"] == 0
    assert manifest["started_at"] < manifest["finished_at"]
    assert manifest["run_id"] == run.name and manifest["experiment_id"] == "E061"
    assert manifest["environment"]["workers"] <= 6 and manifest["environment"]["threads_per_process"] == 1
    assert len(manifest["cases"]) == 30
    assert {f"{model}-t{tr}-r{rep}" for model,tr,rep in manifest["cases"]} == {
        f"{key}-r{r}" for key in MATRIX for r in (0, 1)}
    sources = manifest["source_versions"]
    assert sources["pins"]["MQSim"]["commit"] == "51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16"
    for file, expected in sources["sha256"].items():
        verified(raw / "source" / file, expected)
    assert sources["pins"] == read(raw / "source/pins.json")
    files = {str(f.relative_to(ROOT)) for f in raw.rglob("*") if f.is_file()}
    assert files == set(manifest["raw_sha256"])
    assert {f for f in files if (ROOT / f).stat().st_size} == set(manifest["raw_paths"])
    for file, expected in manifest["raw_sha256"].items():
        verified(ROOT / file, expected)
    verified(raw / "input/fees.csv", SHA_FEES)
    for rep in (0, 1):
        verified(raw / f"input/commands{rep}.bin", SHA_SQ)
    assert {x.parent.name for x in raw.glob("*/stats.json")} == {
        f"{key}-r{r}" for key in MATRIX for r in (0, 1)}
    models = {}
    for key, (mode, width, tr) in MATRIX.items():
        windows = []
        for r in (0, 1):
            path = raw / f"{key}-r{r}"
            verify_args(path, mode, width, tr, r)
            proof = old["input"][r]
            w = inspect_window(path, r, width, tr, costs[32*r:32*r+32], proof)
            m = read(path / "stats.json")
            w["media"] = media(m, mode, width, tr, proof["busiest"])
            if mode in {"legacy", "conservative"}:
                # No hits or joins in the frozen workload. Late release must
                # preserve the entire prior wire and group ledger, not just QPS.
                orig = INPUT / f"r{r}"
                for file in ("ack.u32", "bells.csv", "groups.csv"):
                    verified(path / file, sha(orig / file))
                for field, value in read(orig / "stats.json").items():
                    assert m[field] == value, (path, field)
            windows.append(w)
        summary = paired(windows)
        summary["both_38000"] = all(w["reaches_38000"] for w in windows)
        summary["difference_qps"] = summary["pooled_qps"] - old["pooled_qps"]
        models[key] = summary
    return dict(run=str(run.relative_to(ROOT)), manifest_sha256=sha(run / "run.json"),
                files=len(files), frozen_inputs=old["input"], baseline=old["pooled_qps"],
                total_windows=2*len(models), total_pages=2*len(models)*N, models=models)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(verify_run(parser.parse_args().run.resolve()), indent=2))
