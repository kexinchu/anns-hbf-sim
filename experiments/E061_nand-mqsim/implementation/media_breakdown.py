"""Read the frozen E061 pair of windows, preserving ps, 1/3 ps and byte units."""
import csv
import filecmp
import json
from pathlib import Path
import sys


def read_case(raw, case):
    controls = []
    for rep in (0, 1):
        root = raw / f"{case}-r{rep}"
        a = json.loads((root / "stats.json").read_text())
        assert a["drained"] and a["rep"] == rep and a["pages"] == a["delivered"] == a["cq_retired"] == 11559448
        assert a["senses"] == a["pages"] and not a["cache_hits"] and not a["cache_stalls"]
        with (root / "groups.csv").open() as f:
            elapsed = [int(g["end"]) - int(g["admit"]) for g in csv.DictReader(f) if int(g["group"])]
        assert len(elapsed) == 16
        if "nand_mode" in a:
            assert a["nand_drained"] and a["nand_core_transfers"] == a["pages"]
            assert a["nand_plane_sense_ps"] == a["senses"] * a["tr_us"] * 1_000_000
            assert a["nand_latch_evictions"] + 4096 == a["senses"]
            assert a["nand_commands"] + a["nand_grouped_pages"] - a["nand_multiplane_commands"] == a["senses"]
        controls.append((a, sum(elapsed)))
    pair = [a for a, _ in controls]
    total = sum(a["wall_ticks"] for a in pair)
    n = sum(a["pages"] for a in pair)
    cmd = sum(a["nand_commands"] for a in pair) if case != "legacy-t2" else 0
    groups = sum(a.get("nand_grouped_pages", 0) for a in pair)
    for a in pair:
        assert a["tr_us"] == int(case[-1])
    return dict(
        case=case,
        pooled_qps=2048 * 3e12 / total,
        return_TBps=n * 4096 * 3 / total,
        r0_qps=1024 * 3e12 / pair[0]["wall_ticks"],
        r1_qps=1024 * 3e12 / pair[1]["wall_ticks"],
        r0_mean_batch_ms=controls[0][1] / 16 / 3e9,
        r1_mean_batch_ms=controls[1][1] / 16 / 3e9,
        # miss and page counts are identical here. The waits are per-page
        # queueing times. Do not add them to end-to-end wall time.
        wait_before_sense_ns=sum(a["bank_wait_ps"] for a in pair) / n / 1000,
        wait_before_core_ns=sum(a["core_wait_ps"] for a in pair) / n / 1000,
        mean_planes_sensing=n * int(case[-1]) * 1e6 * 3 / total,
        peak_planes_sensing=max(a["nand_peak_sensing"] for a in pair) if cmd else "",
        die_peak_planes_sensing=max(a["nand_peak_die_sensing"] for a in pair) if cmd else "",
        mean_command_width=n / cmd if cmd else "",
        grouped_page_fraction=groups / n if cmd else "",
    )


def main(raw, path):
    if not __debug__:
        raise ValueError("enable assertions")
    raw = Path(raw)
    for rep in (0, 1):
        old, control = raw / f"legacy-t2-r{rep}", raw / f"conservative-t2-r{rep}"
        for artifact in ("ack.u32", "groups.csv", "bells.csv"):
            assert filecmp.cmp(old / artifact, control / artifact, shallow=False)
    cases = ["legacy-t2", "conservative-t2", "multi-t2"]
    cases += [f"p{n}-t{tr}" for n in (1, 2, 4, 8) for tr in (2, 3, 4)]
    rows = [read_case(raw, c) for c in cases]
    with Path(path).open("x") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
