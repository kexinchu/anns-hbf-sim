"""Feed real LAION vectors from their original HBF pages into 16 stratified CUDA queries."""
import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import cupy as cp
import numpy as np

from hbf_ftl_address_layout import AddressMedia, PAGE, sha256, trace_counts, write_corpus_image
from hbf_ftl_cuda_closure import CheckedEndpoint, ResidentMedia


QUERY_IDS = tuple(range(128, 4096, 256))


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


class PairedEndpoint(CheckedEndpoint):
    def select(self, media):
        elapsed = super().select(media)
        if isinstance(media, CudaReturns):
            # Run the native query on every trial. Near the shortlist boundary
            # it can return a different set, which would confound the comparison
            # between two media profiles. Record every change before restoring
            # the shortlist produced by the resident CUDA reference.
            live = self.hids[0].tolist()
            media.live_added = sorted(set(live) - set(media.frozen_ids))
            media.live_dropped = sorted(set(media.frozen_ids) - set(live))
            media.live_reordered_positions = sum(x != y for x, y in zip(live, media.frozen_ids, strict=True))
            self.hids[0] = media.frozen_ids
        return elapsed


def collect(endpoint, arm, directory, queries, archived):
    plans, page_hashes = {}, {}
    for query_id in QUERY_IDS:
        pages = []
        media = ResidentMedia(None, directory, sample=pages, sample_all=True)
        media.cuda_gaps = []
        endpoint.graph_trace = []
        answer, _ = endpoint.batch(queries[query_id:query_id+1], media, False)
        np.testing.assert_array_equal(answer[0], archived[query_id])
        rounds = [list(map(int, group)) for group in pages]
        assert len(rounds) == (1 if arm == "ivf" else 24)
        for group in rounds:
            assert len(set(group)) == len(group)
            for page in group:
                if page not in page_hashes:
                    page_hashes[page] = array_sha(endpoint.base[page])
        plans[query_id] = dict(groups=rounds, cuda_wait_ps=media.cuda_gaps, answer=answer[0].tolist(),
                               beam=endpoint.graph_trace,
                               candidates=endpoint.hids[0].tolist() if arm == "ivf" else [])
    if arm == "graph-exact":
        # Independent CPU reconstruction of the 32-lane FP32 graph search on
        # these archived inputs, checked against the historical ordered Top-10.
        ordered_sets = [[sorted(group) for group in plans[q]["groups"]] for q in QUERY_IDS]
        checksum = hashlib.sha256(json.dumps(ordered_sets, separators=(",", ":")).encode()).hexdigest()
        assert checksum == "65889beed27bd12e4d92972ebc4180cb21388388bace7e6b7b0f961cec5a1a56"
    with gzip.open(directory / "resident.json.gz", "wt") as output:
        json.dump(plans, output, separators=(",", ":"))
    with gzip.open(directory / "payload-sha256.tsv.gz", "wt") as output:
        output.write("corpus_page\tsha256\n")
        for page, h in sorted(page_hashes.items()):
            output.write(f"{page}\t{h}\n")
    endpoint.base = None
    assert endpoint.physical_slots is None
    return plans, page_hashes


class TimedAddressMedia(AddressMedia):
    def receive(self):
        fields = super().receive()
        if fields[0] == "PAGE":
            self.arrivals.append((int(fields[1]) // PAGE, int(fields[3])))
        return fields


class CudaReturns:
    """Endpoint gathers read only verified payloads produced by the server."""

    payload = True

    def __init__(self, media, query_id, plan, checksums, page_log):
        self.host = media
        self.query_id = query_id
        self.rounds = iter(plan["groups"])
        self.gaps = iter(plan["cuda_wait_ps"])
        self.checksums = checksums
        self.page_log = page_log
        self.payload_pages = {}
        self.round_number = 0
        self.order_changes = 0
        self.page_reads = 0
        self.frozen_ids = plan["candidates"]
        self.live_added = []
        self.live_dropped = []
        self.live_reordered_positions = 0

    def begin(self):
        self.host.command("BEGIN")

    def wait(self, measured):
        self.host.wait_gap(self.gaps)

    def fetch(self, pages):
        expected = next(self.rounds)
        actual = list(map(int, pages))
        assert len(actual) == len(expected) and set(actual) == set(expected)
        # Native GPU deduplication can change the thread that owns a duplicate.
        # Retain this observation and issue in the resident CUDA first-seen order.
        self.order_changes += int(actual != expected)
        self.host.arrivals = []
        before = self.host.now
        returned = self.host.fetch_pages(expected, 0, PAGE)
        self.payload_pages.clear()
        for page, ready in self.host.arrivals:
            payload = returned[page]
            assert hashlib.sha256(payload).hexdigest() == self.checksums[page]
            self.payload_pages[page] = np.frombuffer(payload, dtype="<f4").reshape(2, 512)
            self.page_log.write(f"{self.query_id}\t{self.round_number}\t{page}\t{before}\t{ready}\n")
        assert len(self.host.arrivals) == len(expected)
        self.round_number += 1
        self.page_reads += len(expected)
        return self.host.now - before


def run(args, arm, endpoint, queries, truth, plans, checksums, files, threshold):
    label = "off" if not threshold else "strict"
    directory = args.out / arm
    trace = directory / f"{label}.trace"
    rows = []
    with TimedAddressMedia(args.server, files, (2, 2, 2720000, 20000000, 100000000, 1),
                          threshold, bool(threshold), trace) as host, gzip.open(directory / f"{label}-pages.tsv.gz", "wt") as page_log:
        page_log.write("query\tround\tcorpus_page\tround_start_ps\tpage_ready_ps\n")
        for q in QUERY_IDS:
            delivery = CudaReturns(host, q, plans[q], checksums, page_log)
            endpoint.graph_trace = []
            old_senses = host.senses
            old = host.now
            answer, times = endpoint.batch(queries[q:q+1], delivery, False)
            np.testing.assert_array_equal(answer[0], plans[q]["answer"])
            assert endpoint.graph_trace == plans[q]["beam"]
            if arm == "ivf":
                assert endpoint.hids[0].tolist() == plans[q]["candidates"]
            assert next(delivery.rounds, None) is None and next(delivery.gaps, None) is None
            assert endpoint.base is None and endpoint.physical_slots is None
            rows.append(dict(query=q, answer=answer[0].tolist(), recall_at_10=len(set(answer[0]) & set(truth[q]))/10,
                             page_reads=delivery.page_reads, rounds=delivery.round_number,
                             rounds_with_reordered_gpu_pages=delivery.order_changes,
                             live_ivf_added_ids=delivery.live_added, live_ivf_dropped_ids=delivery.live_dropped,
                             live_ivf_reordered_positions=delivery.live_reordered_positions,
                             query_ps=host.now-old, media_ps=times["media_ps"], demand_senses=host.senses-old_senses,
                             completed_migrations=host.counts()["refreshes"]))
        before_drain = host.now
        host.command("DRAIN")
        physical, stats, pool = host.physical_counts(), host.counts(), host.inventory()
        assert stats["inflight"] == 0 and pool["live"] == 1984 and pool["free"] == pool["spares"] == 12
        assert sum(r["demand_senses"] for r in rows) == physical["demand_senses"]
        assert not threshold or physical["peak_per_erase_epoch"] <= threshold
    independent, pressure = trace_counts(trace, threshold)
    assert physical == independent and stats["refreshes"] == pressure["migration_commits"]
    with trace.open("rb") as src, gzip.open(trace.with_suffix(".trace.gz"), "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    trace.unlink()
    return dict(physical_threshold=threshold, headroom=bool(threshold), records=rows, ftl=stats, physical=physical,
                pool=pool, drain_ps=host.now-before_drain, **pressure)


def native_variability(args, frozen, queries, archived, base, native):
    """Repeat the unmodified native search and score each live shortlist on its own."""
    endpoint = CheckedEndpoint(args.archive, frozen, "ivf", 1, 40, 24, native, None)
    report = dict(native_sha256=sha256(native), query_ids=QUERY_IDS, repeats=args.native_repeats_only, queries={})
    try:
        with gzip.open(args.out / "native-trials.jsonl.gz", "wt") as raw:
            for q in QUERY_IDS:
                sets, trials = [], []
                for rep in range(args.native_repeats_only):
                    resident = ResidentMedia(None, args.out)
                    resident.cuda_gaps = []
                    answer, _ = endpoint.batch(queries[q:q+1], resident, False)
                    ids = endpoint.hids[0].copy()
                    approx = endpoint.distance[0].get()
                    assert np.all(np.isfinite(approx)) and len(ids) == len(approx) == 256
                    diff = base[ids] - queries[q]
                    exact = np.sum(diff * diff, axis=1, dtype=np.float32)
                    cpu_answer = ids[np.lexsort((ids, exact))[:10]].tolist()
                    assert cpu_answer == answer[0].tolist()
                    sets.append(set(ids.tolist()))
                    trials.append((ids, approx, cpu_answer))
                    # IEEE float32 bit patterns pair with the ID at the same index.
                    raw.write(json.dumps(dict(query=q, trial=rep, ids=ids.tolist(), approximate_f32_bits=approx.view(np.uint32).tolist(),
                                              exact_l2sq_f32_bits=exact.view(np.uint32).tolist(), cpu_top10=cpu_answer,
                                              gpu_top10=answer[0].tolist()), separators=(",", ":")) + "\n")
                varying = set.union(*sets) - set.intersection(*sets)
                members = {}
                for ident in sorted(varying):
                    observations = []
                    for rep, (ids, approx, _) in enumerate(trials):
                        at = np.flatnonzero(ids == ident)
                        if at.size:
                            i = at.item()
                            score, cutoff = float(approx[i]), float(approx.max())
                            observations.append(dict(trial=rep, native_position=i+1, approximate_score=score,
                                rank_low=int((approx < score).sum())+1, rank_high=int((approx <= score).sum()),
                                worst_returned_approximate_score=cutoff, delta_from_cutoff=score-cutoff))
                    members[ident] = observations
                report["queries"][q] = dict(distinct_sets=len({frozenset(s) for s in sets}), variable_ids=members,
                    trials_differing_from_first=sum(s != sets[0] for s in sets),
                    distinct_ordered_top10=len({tuple(t[2]) for t in trials}),
                    archive_match_count=sum(t[2] == archived[q].tolist() for t in trials))
                print(f"q{q}: {report['queries'][q]['distinct_sets']} native shortlists, {len(varying)} varying IDs", flush=True)
    finally:
        endpoint.close()
    (args.out / "native-stability.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server","archive","out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--threshold", type=int, default=288)
    parser.add_argument("--arms", nargs="+", choices=("ivf", "graph-exact"), default=("ivf", "graph-exact"),
                        help="run a subset of arms when completing a partial archive")
    parser.add_argument("--native-repeats-only", type=int, metavar="COUNT",
                        help="run independent native IVF calls per query and retain every returned ID and distance")
    args = parser.parse_args()
    if args.threshold <= 256:
        parser.error("--threshold must allow demand after a 256-page source copy")
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = args.archive / "graph-v1"
    queries = np.load(frozen / "query.npy", mmap_mode="r")
    truth = np.load(frozen / "truth.npy", mmap_mode="r")
    base_path = args.archive / "data/base.npy"
    base = np.load(base_path, mmap_mode="r")
    assert base.shape == (1_000_000, 512) and base.flags.c_contiguous and base.dtype == np.dtype("<f4")
    native = frozen / "native256.so"
    if args.native_repeats_only is not None:
        if args.native_repeats_only < 2:
            parser.error("repeated native trials require at least two calls per query")
        archived = np.load(frozen / "ivf-b1-i24-p40-s0-n4096.npy", mmap_mode="r")
        with (args.archive / "hbf-gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            native_variability(args, frozen, queries, archived, base, native)
        return
    report = dict(query_ids=QUERY_IDS, queries_sha256=array_sha(queries[list(QUERY_IDS)]),
                  server_sha256=sha256(args.server), base_sha256=sha256(base_path), native_sha256=sha256(native),
                  sampling="middle index of each of 16 equal strata in first 4096 archived queries; batch size 1",
                  scheduler="reference GPU first-occurrence page order and identical measured CUDA waits in paired profiles",
                  arms={})
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        files = write_corpus_image(Path(tmp), base, base_path)
        with (args.archive / "hbf-gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
            for arm in args.arms:
                directory = args.out / arm
                directory.mkdir(exist_ok=True)
                baseline_path = frozen / f"{arm}-b1-i24-p40-s0-n4096.npy"
                archived = np.load(baseline_path, mmap_mode="r")
                assert archived.shape == (4096, 10)
                endpoint = PairedEndpoint(args.archive, frozen, arm, 1, 40, 24, native, None)
                try:
                    plans, hashes = collect(endpoint, arm, directory, queries, archived)
                    print(f"{arm} resident archive check passed; {len(hashes)} unique pages", flush=True)
                    case = report["arms"][arm] = dict(archive_ordered_top10_sha256=sha256(baseline_path),
                                                       distinct_corpus_pages=len(hashes), profiles={})
                    for value in (0, args.threshold):
                        profile_started = monotonic()
                        case["profiles"][str(value)] = run(args, arm, endpoint, queries, truth, plans, hashes, files, value)
                        case["profiles"][str(value)]["wall_seconds"] = monotonic() - profile_started
                        report["wall_seconds"] = monotonic() - started
                        (args.out / "verdict.json").write_text(json.dumps(report,indent=2)+"\n")
                        print(f"{arm} X={value}: {case['profiles'][str(value)]['ftl']['refreshes']} migrations", flush=True)
                finally:
                    endpoint.close()


if __name__ == "__main__":
    main()
