"""Verify the production staging stack selector, including a partially elapsed HBM burst."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PAGE = 4096
AUDIT = Path(__file__).resolve().parents[1] / "calibration/hbf-cohort-reuse"


def call(root, server, pages, frames, options, commands, bad=False):
    expected = {p: hashlib.shake_256(f"stage-page-{p}".encode()).digest(PAGE) for p in pages}
    (root / "pages").write_text("".join(f"{p}\n" for p in sorted(pages)))
    (root / "data").write_bytes(b"".join(expected[p] for p in sorted(pages)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_")}
    env.update(HBF_PAYLOAD_IMAGE=str(root / "data"), HBF_FTL_TRACE=str(root / "trace"))
    result = subprocess.run(
        [
            server,
            root / "pages",
            "--ftl",
            "0",
            "1",
            "1",
            "2720000",
            "20000000",
            "100000000",
            "3",
            "--host-channels",
            "16",
            "--ocp-512gib",
            "--pool",
            "1",
            "--frames",
            str(frames),
            *options,
        ],
        input="\n".join([*commands, "QUIT", ""]),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    if bad:
        assert result.returncode and "READY" not in result.stdout
        return
    assert result.returncode == 0, result.stderr
    groups = []
    stages = []
    returned = []
    commits = None
    last_read = None
    for line in result.stdout.splitlines():
        tag, *f = line.split()
        if tag in ("ASYNC-PAGE", "PAGE"):
            if tag == "ASYNC-PAGE":
                groups.append(int(f.pop(0)))
            addr, size, ready = map(int, f[:3])
            p, offset = divmod(addr, PAGE)
            assert bytes.fromhex(f[3]) == expected[p][offset : offset + size]
            returned.append((addr, size, ready))
        elif tag == "HBM-STAGE":
            stacks, channels, pcs, burst, stripe, cap = map(int, f[:6])
            assert (channels, pcs, burst, stripe, cap) == (8, 2, 32, 256, 1 << 20)
            pairs = list(map(int, f[6:]))
            assert len(pairs) == stacks * channels * pcs * 2
            stages.append((stacks, pairs[::2], pairs[1::2]))
        elif tag == "FTL":
            commits = int(f[0])
        elif tag == "READ":
            last_read = int(f[0])
    return stages, returned, groups, commits, last_read


def test(root, server):
    destinations = list(range(128))
    wave = "READ rolling 128 " + " ".join(f"{p * PAGE} {PAGE}" for p in destinations)
    samples = []
    for expected_stacks, options in ((1, []), (1, ["--hbm-stacks", "1"]), (2, ["--hbm-stacks", "2"])):
        stages, pages, _, commits, end = call(
            root, server, destinations, 64, options, ["HBM-STAGE", wave, "DRAIN", "HBM-STAGE", "FTL"]
        )
        assert commits == 0 and sorted(addr // PAGE for addr, _, _ in pages) == destinations
        assert all(size == PAGE for _, size, _ in pages)
        (s0, counts0, time0), (s1, counts, time) = stages
        assert s0 == s1 == expected_stacks and not any(counts0 + time0)
        assert sum(counts) == 2 * PAGE * len(destinations) // 32 and min(counts) > 0 and max(time) <= end
        samples.append((stages, pages, end))
    assert samples[0] == samples[1] and samples[2][2] < 0.85 * samples[0][2]
    for value in (["0"], ["3"], ["2", "--hbm-stacks", "2"], []):
        call(root, server, [0], 1, ["--hbm-stacks", *value], [], bad=True)
    for stacks in (1, 2):
        options = ["--hbm-stacks", str(stacks), "--cecc-at", "0", "1"]
        call(root, server, [0], 1, options, ["READ rolling 1 0 64", "DRAIN"])
        landed = next(
            int(r.split()[-1])
            for r in (root / "trace").read_text().splitlines()
            if r.startswith("FG-COMPLETE ")
        )
        ops = [
            "OFFER 99 1 0 64",
            f"POLL {landed}",
            "HBM-STAGE",
            f"POLL {landed + 5000}",
            "HBM-STAGE",
            "DRAIN",
            "HBM-STAGE",
            "POLL NEXT",
            "READ rolling 1 0 4096",
            "FTL",
            "HBM-STAGE",
        ]
        stages, pages, groups, commits, _ = call(root, server, [0], 1, options, ops)
        assert groups == [99] and commits == 1 and [r[:2] for r in pages] == [(0, 64), (0, 4096)]
        assert stages[0][0] == stacks and sum(stages[0][1]) == 1 and sum(stages[0][2]) == 0
        assert stages[1][1] == stages[0][1] and sum(stages[1][2]) == 5000
        assert sum(stages[2][1]) * 32 == 2 * (64 + PAGE) and sum(stages[3][1]) * 32 == 2 * (
            64 + 2 * PAGE
        )
    print("PASS default and two-stack data, capacity, migration, active-burst accounting and timing")


def full(root, server, out):
    sys.path.insert(0, str(AUDIT))
    from service_bounds import PAGES, measure

    reference = json.loads((AUDIT / "stage-intervention.json").read_text())
    data = b"".join(hashlib.shake_256(f"bw-{p}".encode()).digest(PAGE) for p in range(PAGES))
    assert hashlib.sha256(data).hexdigest() == reference["payload_sha256"]
    (root / "data").write_bytes(data)
    (root / "pages").write_text("".join(f"{p}\n" for p in range(PAGES)))
    rows = []
    for before in reference["rows"]:
        after = measure(
            root,
            server,
            before["channels"],
            before["frames"],
            before["grade"],
            data,
            public_stacks=before["hbm_stacks"],
        )
        assert after == before
        rows.append(after)
    out.write_text(
        json.dumps(
            dict(
                server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                intervention_sha256=reference["hashes"]["binary"],
                payload_sha256=reference["payload_sha256"],
                exact_match=True,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("--full-result", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        server = args.server.resolve()
        test(root, server)
        if args.full_result:
            full(root, server, args.full_result)
