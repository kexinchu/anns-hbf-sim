"""Run native IVF and graph queries on equally powered snapshots at three patrol phases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

import cupy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from hbf_ftl_address_layout import sha256, trace_counts
from hbf_ftl_cuda_closure import CheckedEndpoint
from hbf_ftl_cuda_original_sample import CudaReturns, TimedAddressMedia

LIFE = 86_400_000_000_000_000  # 24 h at the 85 C reference
LEAD = 10_000_000_000          # explicit 10 ms patrol scheduling policy
PHASES = {"fresh": None, "early": 1_000_000_000, "late": 8_000_000_000}
TIMING = (2, 2, 2_720_000, 20_000_000, 100_000_000, 1)


def evaluate(arm, phase, host, archive, out, refs):
    tag = f"{arm}-{phase}"
    plan_path = refs / f"{arm}-resident.json.gz"
    with gzip.open(plan_path, "rt") as reader:
        plan = json.load(reader)
    hashes = {int(k): v for k, v in plan["payload_sha256"].items()}
    graph = archive / "graph-v1"
    queries = np.load(graph / "query.npy", mmap_mode="r")[:1]
    truth = np.load(graph / "truth.npy", mmap_mode="r")[0].tolist()
    endpoint = CheckedEndpoint(archive, graph, arm, 1, 40, 24, graph / "native256.so", None)
    endpoint.base = None
    endpoint.graph_trace = []
    try:
        with gzip.open(out / (tag + "-pages.tsv.gz"), "wt") as ledger:
            delivery = CudaReturns(host, 0, plan, hashes, ledger)
            assert endpoint.physical_slots is None and host.inventory()["live"] == 1984
            answer, times = endpoint.batch(queries, delivery, False)
        assert answer[0].tolist() == truth == plan["answer"]
        assert next(delivery.rounds, None) is None and next(delivery.gaps, None) is None
        assert endpoint.graph_trace == [(tuple(r), tuple(keys)) for r, keys in plan["beam"]]
        if arm == "ivf":
            assert sorted(endpoint.hids[0].tolist()) == sorted(plan["candidates"])
    finally:
        endpoint.close()
    end = host.now
    if host.now < 9_000_000_000:
        host.command(f"WAIT {9_000_000_000-host.now-1}")
    host.command("DRAIN")
    assert host.retention_counts()["retention_refreshes"] == int(phase != "fresh")
    assert host.page_generation(0) == int(phase != "fresh")
    host.send("RET-LATE")
    _, refreshed, late, over = host.receive()
    assert (int(refreshed), int(late), int(over)) == (int(phase != "fresh"), 0, 0)
    return dict(arm=arm, phase=phase, top10=truth, media_ps=int(times["media_ps"]), end_ps=end,
                drained_ps=host.now, rd=host.physical_counts(), rounds=delivery.round_number,
                pages=delivery.page_reads, ref_sha256=sha256(plan_path), physical_generation=host.page_generation(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("image", type=Path, help="full.pages and full.payload in original LAION order")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    refs = ROOT / "calibration/laion-cecc"
    image = args.image / "full.pages", args.image / "full.payload"
    assert image[1].stat().st_size == 500_000 * 4096
    records = {}
    with tempfile.TemporaryDirectory() as tmp, (args.archive / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        scratch = Path(tmp)
        def open_host(arm, phase):
            options = ["--retention", LIFE, 85000, 1040, "--retention-lead", LEAD]
            tag = f"{arm}-{phase}"
            if PHASES[phase] is not None:
                path = scratch / (tag + ".ages")
                path.write_text(f"0 {LIFE - LEAD - PHASES[phase]}\n")
                options.extend(["--retention-history", path])
            return TimedAddressMedia(args.server, image, TIMING, 0, False, scratch/tag, options=options)
        # Separate device processes install identical full images concurrently.
        # CUDA endpoints run serially and own the shared device lock.
        for arm in ("ivf", "graph-exact"):
            with ThreadPoolExecutor(3) as workers, ExitStack() as active:
                futures = {p: workers.submit(open_host, arm, p) for p in PHASES}
                hosts = {p: active.enter_context(f.result()) for p, f in futures.items()}
                for phase, host in hosts.items():
                    tag = f"{arm}-{phase}"
                    records[tag] = evaluate(arm, phase, host, args.archive, args.out, refs)
                    print(tag, records[tag]["media_ps"], flush=True)
            for phase in PHASES:
                tag = f"{arm}-{phase}"
                trace = scratch/tag
                rd, pressure = trace_counts(trace, 0)
                assert rd == records[tag]["rd"] and pressure["migration_commits"] == int(phase != "fresh")
                lifecycle = {}
                with trace.open() as reader:
                    for line in reader:
                        row = line.split()
                        if row[0] in ("RET-DUE", "START", "COMMIT"):
                            lifecycle.setdefault(row[0], []).append(list(map(int, row[1:])))
                if phase != "fresh":
                    assert lifecycle["RET-DUE"] == [[0, 0, PHASES[phase]]]
                records[tag]["lifecycle"] = lifecycle
                with trace.open("rb") as src, gzip.open(args.out/(tag + ".trace.gz"), "wb", compresslevel=1) as dst:
                    shutil.copyfileobj(src, dst)
    report = dict(lifetime_at_85C_ps=LIFE, lead_equivalent_ps=LEAD, initial_due_ps=PHASES,
                  device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), server_sha256=sha256(args.server),
                  backing_sha256=sha256(image[1]), cases=records)
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
