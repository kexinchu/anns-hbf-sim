"""Output cold full-page service rates from READY, validating data and all physical sense/core events."""

from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PAGE = 4096
SENSE_PS = 2_720_000
PAGES = 512


def measure(root, server, channels, frames, grade, payload, audit_stacks=None, public_stacks=None):
    trace = root / "trace"
    env = {key: value for key, value in os.environ.items() if not key.startswith("HBF_")}
    if audit_stacks:
        env["ANNS_AUDIT_HBM_STACKS"] = str(audit_stacks)
    env.update(HBF_FTL_TRACE=str(trace), HBF_PAYLOAD_IMAGE=str(root / "data"))
    cmd = [
        server,
        root / "pages",
        "--ftl",
        "0",
        "1",
        "1",
        str(SENSE_PS),
        "20000000",
        "100000000",
        str(grade),
        "--host-channels",
        str(channels),
        "--ocp-single-stack",
        "--frames",
        str(frames),
    ]
    if public_stacks:
        assert not audit_stacks
        cmd += ["--hbm-stacks", str(public_stacks)]
    if channels == 16:
        cmd += ["--ocp-512gib", "--pool", "1"]
    wave = " ".join(f"{page * PAGE} {PAGE}" for page in range(PAGES))
    stage_query = "HBM-STAGE\n" if public_stacks else ""
    out = subprocess.run(
        cmd,
        input=f"READ rolling {PAGES} {wave}\nDRAIN\nFTL\nRD-PHYS\nCAPACITY\n{stage_query}QUIT\n",
        text=True,
        capture_output=True,
        env=env,
        timeout=60,
        check=True,
    )
    ready = {}
    hbm_lanes = {}
    for line in out.stdout.splitlines():
        row = line.split()
        if row[0] == "PAGE":
            addr, size, t = map(int, row[1:4])
            assert addr % PAGE == 0 and addr not in ready and 0 <= addr < len(payload)
            assert size == PAGE and bytes.fromhex(row[4]) == payload[addr : addr + PAGE]
            ready[addr] = t
        elif row[0] == "READ":
            end, n, _, _, peak = map(int, row[1:])
        elif row[0] == "AUDIT-HBM":
            lane, bursts, elapsed = map(int, row[1:])
            assert lane not in hbm_lanes and elapsed > 0
            hbm_lanes[lane] = (bursts, elapsed)
        elif row[0] == "HBM-STAGE":
            geometry = list(map(int, row[1:7]))
            assert geometry == [public_stacks, 8, 2, 32, 256, 1 << 20]
            pairs = list(map(int, row[7:]))
            assert len(pairs) == 2 * 16 * public_stacks
            hbm_lanes = dict(enumerate(zip(pairs[::2], pairs[1::2])))
        elif row[0] == "CAPACITY":
            capacity = list(map(int, row[1:]))
            assert capacity[-4:] == [channels, 1, 16, grade]
            if channels == 16:
                assert capacity[0] == 512 * 2**30
        elif row[0] == "RD-PHYS":
            assert list(map(int, row[1:4])) == [PAGES, 0, PAGES]
        elif row[0] == "FTL":
            assert not any(map(int, row[1:]))
    assert len(ready) == n == PAGES and peak == frames and max(ready.values()) == end
    core, delay, last, nand = Counter(), Counter(), Counter(), Counter()
    for line in trace.read_text().splitlines():
        row = line.split()
        if row[0] == "CORE":
            ch, link, arr, start, finish = map(int, row[1:])
            assert link == 0 and start == max(arr, last[ch]) and finish - start == 256000
            core[ch] += finish - start
            delay[ch] += start - arr
            last[ch] = finish
        elif row[:2] == ["NAND", "sense-issue"]:
            nand[int(row[4])] += 1
    assert list(core.keys()) and sum(core.values()) == PAGES * 256000 and sum(nand.values()) == PAGES
    assert all(nand[ch] == PAGES // channels for ch in range(channels))
    module_rate = {1: 48, 3: 188}[grade]
    response_ps = (64_000 + module_rate - 1) // module_rate
    bounds = dict(
        response_wire=channels * 64_000 / response_ps,
        cold_core=channels * 16,
        pure_sense_bank=channels * 16 * PAGE * 1000 / SENSE_PS,
        cold_frames=frames * PAGE * 1000 / (SENSE_PS + 256000),
        staging=(audit_stacks or public_stacks or 1) * 16 * 32 / (11.25 + 15.625),
    )
    rate = PAGES * PAGE * 1000 / end
    assert rate <= min(bounds.values())
    summary = dict(
        channels=channels,
        frames=frames,
        grade=grade,
        exported_capacity_bytes=capacity[0],
        application_aperture_bytes=capacity[1],
        completed_pages=n,
        valid_bytes=len(payload),
        first_ready_ps=min(ready.values()),
        last_ready_ps=end,
        observed_payload_GBps=rate,
        hard_ceiling_GBps=bounds,
        mean_core_wait_ns=sum(delay.values()) / PAGES / 1000,
        per_channel_core_busy_fraction=[core[i] / end for i in range(channels)],
    )
    stacks = audit_stacks or public_stacks
    if stacks:
        assert sorted(hbm_lanes) == list(range(16 * stacks))
        assert sum(size for size, _ in hbm_lanes.values()) * 32 == 2 * len(payload)
        summary["hbm_stacks"] = stacks
        summary["bursts_by_pseudo_channel"] = [hbm_lanes[k][0] for k in sorted(hbm_lanes)]
        summary["busy_fraction_by_pseudo_channel"] = [hbm_lanes[k][1] / end for k in sorted(hbm_lanes)]
        assert max(summary["busy_fraction_by_pseudo_channel"]) <= 1
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    server = args.server.resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "pages").write_text("".join(f"{page}\n" for page in range(PAGES)))
        data = b"".join(hashlib.shake_256(f"bw-{page}".encode()).digest(PAGE) for page in range(PAGES))
        (root / "data").write_bytes(data)
        rows = [
            measure(root, server, channels, frames, grade, data)
            for grade in [1, 3]
            for channels, frames in [(2, 1), (2, 8), (2, 64), (1, 64)]
        ]
        for grade, channels, frames in ((1, 8, 128), (3, 16, 8), (3, 16, 128)):
            rows.append(measure(root, server, channels, frames, grade, data))
    args.out.write_text(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                pages=PAGES,
                cold_bytes=PAGES * PAGE,
                payload_sha256=hashlib.sha256(data).hexdigest(),
                units="payload GB/s, decimal; workload time from READY in simulated picoseconds",
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    for row in rows:
        print(
            row["grade"],
            row["channels"],
            row["frames"],
            row["observed_payload_GBps"],
            row["per_channel_core_busy_fraction"],
            flush=True,
        )


if __name__ == "__main__":
    main()
