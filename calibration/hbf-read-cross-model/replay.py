"""Compare cold-bank serialization and decoded-page reuse in two executable HBF models."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PAGE = 4096
READ_NS = (1000, 4000, 8000)
PIN = "8ab183cc511770649c084eb58b048aabfc60afbc"
# Each row is channel, die, bank and page within physical block zero.
CASES = {
    "cold_then_warm": ([[(0, 0, 0, 0)], [(0, 0, 0, 0)]], [1, 0]),
    "four_pages_one_bank": ([[(0, 0, 0, p) for p in range(4)]], [4]),
    "four_banks": ([[(0, 0, b, 0) for b in range(4)]], [1]),
    "two_dies": ([[(0, d, 0, 0) for d in range(2)]], [1]),
    "two_channels": ([[(c, 0, 0, 0) for c in range(2)]], [1]),
}
GEOMETRY = {"hbf-stacks": 1, "hbf-channels": 2, "hbf-dies-per-channel": 2,
            "hbf-planes-per-die": 16, "hbf-blocks-per-plane": 64, "hbf-pages-per-block": 256,
            "hbf-speed-grade": 1, "hbf-gc-low-watermark-pages": 0, "hbf-thermal-enable": False}


def event_page(address):
    ch, die, bank, page = address
    return ch + 2 * (bank + 16 * (die + 2 * page))


def flash_page(address):
    ch, die, bank, page = address
    return ((ch * 2 + die) * 16 + bank) * 64 * 256 + page


def local(binary, out, phases, tr):
    pages = [[event_page(address) for address in phase] for phase in phases]
    image, trace = out / "pages", out / "events"
    image.write_text("".join(f"{p}\n" for p in sorted({p for group in pages for p in group})))
    commands = [f"READ rolling {len(group)} " + " ".join(f"{p*PAGE} {PAGE}" for p in group)
                for group in pages]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HBF_PAYLOAD_")}
    run = subprocess.run([binary, str(image), "--ftl", "0", "2", "2", str(tr * 1000),
                          "75000000", "2000000000", "1"], input="\n".join(commands + ["DRAIN", "QUIT", ""]),
                         text=True, capture_output=True, env={**env, "HBF_FTL_TRACE": str(trace)}, timeout=30)
    assert run.returncode == 0, run.stderr
    rows = [line.split() for line in trace.read_text().splitlines()]
    issues = {int(r[1]): (int(r[2]) // PAGE, int(r[-1])) for r in rows if r[0] == "FG-ISSUE"}
    completes = {int(r[1]): (int(r[2]) // PAGE, int(r[-1])) for r in rows if r[0] == "FG-COMPLETE"}
    assert len(issues) == sum(map(len, phases)) and issues.keys() == completes.keys()
    request_ids = iter(sorted(issues))
    read_rows = [line.split() for line in run.stdout.splitlines() if line.startswith("READ ")]
    assert len(read_rows) == len(phases)
    result = []
    all_senses = Counter(tuple(map(int, (r[4], r[5], r[6], r[8]))) for r in rows
                         if r[:2] == ["NAND", "sense-issue"])
    assert all_senses == Counter({address: 1 for phase in phases for address in phase})
    for group, stats in zip(pages, read_rows):
        ids = [next(request_ids) for _ in group]
        assert sorted(issues[i][0] for i in ids) == sorted(group)
        assert all(issues[i][0] == completes[i][0] and issues[i][1] <= completes[i][1] for i in ids)
        start = min(issues[i][1] for i in ids)
        finish = max(completes[i][1] for i in ids)
        def event_offsets(action):
            return [(int(row[2]) - start) / 1000 for row in rows
                    if row[:2] == ["NAND", action] and start <= int(row[2]) <= finish]
        result.append(dict(hbf_ns=(finish - start) / 1000, senses=int(stats[2]),
                           including_staging_ns=(int(stats[1]) - start) / 1000,
                           sense_issue_offsets_ns=event_offsets("sense-issue"),
                           media_done_offsets_ns=event_offsets("sense-media-finish"),
                           buffer_ready_offsets_ns=event_offsets("sense-finish")))
    return result


def external(out, phases, tr):
    import hbfsim
    from hbfsim_client import Transaction
    result = []
    with hbfsim.open_session("4hbm-4hbf", options={**GEOMETRY, "hbf-read-ns": tr},
                             out_dir=out / "external", static_hbf_blocks_per_plane=1) as session:
        for j, group in enumerate(phases):
            work = [Transaction(id=f"phase{j}read{i}", target="HBF_PHYSICAL", op="R",
                                addr=flash_page(a) * PAGE, bytes=PAGE, issue_ns=0)
                    for i, a in enumerate(group)]
            batch = session.run(work, completions=True)
            assert len(batch.completions) == len(work)
            assert all(c.logical_bytes == PAGE and c.physical_bytes in (0, PAGE) for c in batch.completions)
            result.append(dict(hbf_ns=batch.elapsed_ns,
                               media_pages=sum(c.physical_bytes // PAGE for c in batch.completions)))
    return result


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("server", type=Path)
    p.add_argument("flashlab", type=Path, help="pinned upstream source with its build/hbfsim executable")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    donor = args.flashlab.resolve()
    sys.path.insert(0, str(donor))
    # Use the source archive's embedded Git commit or a normal Git checkout.
    tarball = donor.parent / "flashlab.tar.gz"
    if tarball.exists():
        import tarfile
        with tarfile.open(tarball) as tar:
            assert tar.pax_headers.get("comment") == PIN
    else:
        assert subprocess.check_output(["git", "-C", donor, "rev-parse", "HEAD"], text=True).strip() == PIN
    server = args.server.resolve()
    report = dict(flashlab_commit=PIN, flashlab_executable_sha256=sha(donor / "build/hbfsim"),
                  server_sha256=sha(server), geometry=GEOMETRY, sense_ns=READ_NS, scenarios={})
    with tempfile.TemporaryDirectory() as tmp:
        for case, (phases, predicted_slopes) in CASES.items():
            points = []
            for tr in READ_NS:
                out = Path(tmp) / f"{case}-{tr}"
                out.mkdir()
                here = local(server, out, phases, tr)
                there = external(out, phases, tr)
                for a, b in zip(here, there):
                    assert a["senses"] == b["media_pages"]
                points.append(dict(sense_ns=tr, eventlab=here, flashlab=there))
            slopes = {}
            for engine in ("eventlab", "flashlab"):
                slopes[engine] = []
                for j in range(len(phases)):
                    slopes[engine].append([(b[engine][j]["hbf_ns"] - a[engine][j]["hbf_ns"]) /
                                           (b["sense_ns"] - a["sense_ns"])
                                           for a, b in zip(points, points[1:])])
                    assert all(abs(slope - predicted_slopes[j]) < 1e-6 for slope in slopes[engine][-1]), (
                        case, engine, j, slopes[engine][-1], predicted_slopes[j])
            report["scenarios"][case] = dict(addresses=phases, predicted_slopes=predicted_slopes,
                                             observed_slopes=slopes, points=points)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
