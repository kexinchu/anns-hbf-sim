"""Apply the same exogenous offer times and real ANNS page identities to two physical HBF models."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np


PIN = "8ab183cc511770649c084eb58b048aabfc60afbc"
OFFER_INTERVAL_NS = (4096, 512, 256, 128, 64, 0)
PAGE = 4096
CONFIG = {"hbf-stacks": 1, "hbf-channels": 2, "hbf-dies-per-channel": 2, "hbf-planes-per-die": 16,
          "hbf-blocks-per-plane": 64, "hbf-pages-per-block": 256, "hbf-speed-grade": 1,
          "hbf-gc-low-watermark-pages": 0, "hbf-thermal-enable": False, "hbf-read-ns": 2720}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical(page):
    # EventLab encodes channel/bank/die/page-in-block/block, from low to high.
    rem, ch = divmod(page, 2)
    rem, bank = divmod(rem, 16)
    rem, die = divmod(rem, 2)
    block, row = divmod(rem, 256)
    return ch, die, bank, block, row


def to_external(page):
    ch, die, bank, block, row = physical(page)
    return ((((ch * 2 + die) * 16 + bank) * 64 + block) * 256 + row) * PAGE


def prepare(path):
    with gzip.open(path, "rt") as stream:
        data = list(csv.DictReader(stream))
    group = [r for r in data if int(r["round"]) == 1]
    assert max(Counter(r["round"] for r in data).values()) == len(group)
    original = [int(r["page"]) for r in group]
    assert len(original) == len(set(original))
    seen = Counter()
    compact = []
    for p, r in zip(original, group):
        coord = physical(p)
        assert coord == tuple(int(r[k]) for k in ("channel", "die", "bank", "block", "page_in_block"))
        local = p % 64 + 64 * seen[coord[:3]]
        seen[coord[:3]] += 1
        assert physical(local)[:3] == coord[:3]
        compact.append(local)
    assert len(set(compact)) == len(original)
    return original, compact


def metrics(ready, arrivals):
    latency = ready - arrivals
    assert np.all(latency > 0)
    span = ready.max() - arrivals.min()
    timeline = sorted([(t, 1) for t in arrivals] + [(t, -1) for t in ready])
    q = np.cumsum([n for _, n in timeline])
    assert q.min() >= 0 and q[-1] == 0
    p50, p95, p99 = np.quantile(latency, [.50, .95, .99])
    return dict(page_response_ns=dict(mean=float(latency.mean()), p50=float(p50), p95=float(p95),
                                      p99=float(p99), max=float(latency.max())),
                span_ns=float(span), peak_outstanding=int(q.max()), finite_burst_GB_per_s=float(PAGE * len(ready) / span))


def eventlab(binary, directory, pages, arrivals, tag, core_rate=16):
    path = directory / f"{tag}.arrivals"
    path.write_text("".join(f"{p} {int(time * 1000)}\n" for p, time in zip(pages, arrivals)))
    batch = subprocess.run([binary, path], text=True, capture_output=True, timeout=450)
    if batch.returncode:
        raise RuntimeError(f"{tag} failed: {batch.stderr.strip()}")
    lines = [line.split() for line in batch.stdout.splitlines()]
    assert len(lines) == len(pages) + 1 and lines[-1][0] == "COUNTERS"
    assert [int(x[0]) for x in lines[:-1]] == list(range(len(pages)))
    ready = np.array([int(x[1]) / 1000 for x in lines[:-1]])
    senses, transfers, wait_ps, work_ps = map(int, lines[-1][1:])
    service_ns = PAGE // core_rate if core_rate else 0
    assert senses == len(pages) and transfers == (senses if core_rate else 0)
    assert work_ps == service_ns * 1000 * transfers
    return ready, dict(**metrics(ready, arrivals), senses=senses, core_transfers=transfers,
                       mean_core_link_wait_ns=wait_ps / (1000 * transfers) if transfers else 0,
                       core_link_service_ns=service_ns)


def flashlab(directory, pages, arrivals, tag, extra_options=None):
    import hbfsim
    from hbfsim_client import Transaction
    addresses = [to_external(page) for page in pages]
    options = {**CONFIG, **(extra_options or {})}
    with hbfsim.open_session("4hbm-4hbf", options=options, out_dir=directory / ("flash-" + tag),
                             static_hbf_blocks_per_plane=max(physical(p)[3] for p in pages) + 1) as session:
        tx = [Transaction(id=f"r{i}", target="HBF_PHYSICAL", op="R", addr=a, bytes=PAGE, issue_ns=int(t))
              for i, (a, t) in enumerate(zip(addresses, arrivals))]
        batch = session.run(tx, completions=True)
        by_id = {r.id: r for r in batch.completions}
        assert set(by_id) == {t.id for t in tx}
        done = np.array([by_id[t.id].finish_ns for t in tx])
        assert all(by_id[t.id].arrival_ns == t.issue_ns and by_id[t.id].physical_bytes == PAGE for t in tx)
        observed = session.hbf_wear_snapshot("audit")
        counters = observed["device_workload_totals"]["hbf"]
        assert observed["quiescence"]["verified"] and counters["page_reads"] == len(pages)
        assert counters["mapping_lookup_ops"] == 0 and observed["block_erase_count_sum"] == 0
        assert counters["physical_read_bytes"] == len(pages) * PAGE
        work = {k: v / len(pages) for k, v in counters["stage_work"].items()
                if isinstance(v, (int, float)) and ("wait" in k or "service" in k)}
    return done, dict(**metrics(done, arrivals), senses=len(pages), mean_reported_stage_ns=work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("flashlab", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    other = here.parent / "laion-hbf-page-cross-model"
    build, donor = args.build.resolve(), args.flashlab.resolve()
    tarball = donor.parent / "flashlab.tar.gz"
    if tarball.exists():
        with tarfile.open(tarball) as tar:
            assert tar.pax_headers["comment"] == PIN
    else:
        assert subprocess.check_output(["git", "-C", donor, "rev-parse", "HEAD"], text=True).strip() == PIN
    sys.path.insert(0, str(donor))
    library = build / "eventlab/libhbf_eventlab.a"
    source = here / "eventlab_arrivals.cpp"
    report = dict(flashlab_commit=PIN, flashlab_binary_sha256=digest(donor / "build/hbfsim"),
                  eventlab_library_sha256=digest(library), probe_source_sha256=digest(source),
                  flashlab_options=CONFIG, interval_ns=OFFER_INTERVAL_NS,
                  traffic="q0, real first ready frontier only. Offer at i*time apart (0 = all together); no CUDA delay or HBM staging. Each page is unique and cold.",
                  mapping="Retain (ch,die,bank) and all identities, pack row IDs within each bank. Directly check original physical address layout at zero interval in both models.",
                  traces={})
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        binary = directory / "eventlab-arrivals"
        subprocess.run(["c++", "-O2", "-std=c++20", "-I"+str(build/"eventlab-overlay/include"),
                        str(source), str(library), "-o", str(binary)], check=True)
        for arm in ("ivf", "graph-exact"):
            path = other / arm / "page-pairs.csv.gz"
            original, compact = prepare(path)
            def run(interval):
                tag = f"{arm}-{interval}"
                arrivals = np.arange(len(compact), dtype="int64") * interval
                local_done, local = eventlab(binary, directory, compact, arrivals, tag)
                flash_done, flash = flashlab(directory, compact, arrivals, tag)
                if interval == 0:
                    orig_done, orig_local = eventlab(binary, directory, original, arrivals, tag+"-original")
                    orig_flash_done, orig_flash = flashlab(directory, original, arrivals, tag+"-original")
                    np.testing.assert_array_equal(local_done, orig_done)
                    np.testing.assert_allclose(flash_done, orig_flash_done, rtol=0, atol=1e-5)
                    assert local == orig_local
                    assert abs(flash["span_ns"] - orig_flash["span_ns"]) < 1e-5
                return dict(interval_ns=interval, eventlab=local, flashlab=flash,
                            flash_minus_eventlab_p99_ns=flash["page_response_ns"]["p99"] - local["page_response_ns"]["p99"],
                            original_layout_pairwise_completion_checked=interval == 0)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                points = list(pool.map(run, OFFER_INTERVAL_NS))
            counts = Counter(physical(p)[:3] for p in original)
            report["traces"][arm] = dict(fixture_sha256=digest(path), requests=len(original),
                                         banks_used=len(counts), max_pages_per_bank=max(counts.values()), points=points)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
