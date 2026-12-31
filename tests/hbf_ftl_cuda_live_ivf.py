"""Check live native IVF shortlists against CUDA rescoring of original HBF bytes."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import numpy as np

from hbf_ftl_address_layout import AddressMedia, PAGE, sha256, trace_counts, write_corpus_image
from hbf_ftl_cuda_closure import CheckedEndpoint


class ReturnedBytes:
    payload = True

    def __init__(self, host, base):
        self.host = host
        self.reference = base
        self.payload_pages = {}
        self.pages = []
        self.page_digests = []

    def begin(self):
        self.host.command("BEGIN")

    def wait(self, ps):
        self.host.wait_gap(iter([ps]))

    def fetch(self, requested):
        self.pages = list(map(int, requested))
        before = self.host.now
        returned = self.host.fetch_pages(self.pages, 0, PAGE)
        self.payload_pages.clear()
        self.page_digests = []
        for page in self.pages:
            data = returned[page]
            assert data == self.reference[2*page:2*page+2].tobytes()
            self.page_digests.append(hashlib.sha256(data).hexdigest())
            self.payload_pages[page] = np.frombuffer(data, dtype="<f4").reshape(2, 512)
        return self.host.now - before


class SharedSelectionClock:
    def __init__(self, media):
        self.media = media

    def begin(self):
        for medium in self.media.values():
            medium.begin()

    def wait(self, ps):
        for medium in self.media.values():
            medium.wait(ps)


def live_searches(args, endpoint, query, archived, truth, media, base):
    clock = SharedSelectionClock(media)
    observed = set()
    ordered = set()
    unions = set()
    common = None
    max_error = 0.0
    with gzip.open(args.out / "trials.jsonl.gz", "wt") as raw:
        for trial in range(args.trials):
            selected, _ = endpoint.batch(query[None, :], clock, candidate_only=True)
            ids = selected[0]
            approx = endpoint.distance[0].get()
            assert len(set(ids.tolist())) == len(ids) == 256 and np.isfinite(approx).all()
            diff = base[ids] - query
            cpu = np.sum(diff * diff, axis=1, dtype=np.float32)
            cpu_top = ids[np.lexsort((ids, cpu))[:10]].tolist()
            assert cpu_top == archived.tolist() == truth.tolist()
            pages = list(dict.fromkeys(map(int, ids // 2)))
            arms = {}
            scores_bits = None
            for name, medium in media.items():
                # hids is the live native buffer. Neither arm substitutes IDs.
                assert np.array_equal(endpoint.hids[0], ids)
                assert endpoint.base is None and endpoint.physical_slots is None
                answer, _, io, _ = endpoint.rerank(medium)
                assert medium.pages == pages and answer[0].tolist() == cpu_top
                scores = endpoint.scores[0].get()
                np.testing.assert_allclose(scores, cpu, rtol=1e-6, atol=1e-7)
                max_error = max(max_error, float(np.abs(scores-cpu).max()))
                bits = scores.view("u4").tolist()
                if scores_bits is not None:
                    assert bits == scores_bits
                scores_bits = bits
                arms[name] = dict(gpu_top10=answer[0].tolist(), media_ps=io,
                                  page_sha256=medium.page_digests)
            assert len({tuple(s["page_sha256"]) for s in arms.values()}) == 1
            members = frozenset(map(int, ids))
            observed.add(members)
            ordered.add(tuple(map(int, ids)))
            unions |= members
            common = members if common is None else common & members
            raw.write(json.dumps(dict(trial=trial, ids=ids.tolist(), original_pages=pages,
                           approx_f32_bits=approx.view("u4").tolist(),
                           direct_corpus_l2sq_f32_bits=cpu.view("u4").tolist(),
                           gpu_l2sq_f32_bits_both_arms=scores_bits, cpu_top10=cpu_top,
                           arms=arms), separators=(",", ":")) + "\n")
            print(f"trial {trial+1}/{args.trials}: {len(observed)} different sets", flush=True)
    assert len(observed) >= 2, "live trials did not exhibit membership variability"
    return dict(live_native_calls=args.trials, cuda_payload_reranks=len(media)*args.trials,
                distinct_shortlists=len(observed), distinct_orderings=len(ordered),
                variable_ids=sorted(unions-common), gpu_cpu_max_abs_distance_error=max_error,
                ordered_top10=archived.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "archive", "out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--query", type=int, default=1664)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--threshold", type=int, default=288)
    args = parser.parse_args()
    if args.trials < 8 or args.threshold <= 256:
        parser.error("at least eight trials and a physical ceiling above 256 are required")
    args.out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    base_path = args.archive / "data/base.npy"
    frozen = args.archive / "graph-v1"
    base = np.load(base_path, mmap_mode="r")
    assert base.shape == (1_000_000, 512) and base.dtype == np.dtype("<f4") and base.flags.c_contiguous
    query = np.load(frozen / "query.npy", mmap_mode="r")[args.query]
    truth = np.load(frozen / "truth.npy", mmap_mode="r")[args.query, :10]
    archived = np.load(frozen / "ivf-b1-i24-p40-s0-n4096.npy", mmap_mode="r")[args.query]
    native = frozen / "native256.so"
    thresholds = {"off": 0, "strict": args.threshold}
    report = dict(query=args.query, full_corpus_original_pages=len(base)//2, probes=40,
                  server_sha256=sha256(args.server), base_sha256=sha256(base_path),
                  native_sha256=sha256(native), query_sha256=hashlib.sha256(query.tobytes()).hexdigest(),
                  timing="Each arm includes real CUDA score time; this is a correctness comparison.",
                  ftl_geometry="2 channels, 2 dies each, 16 banks/die, 256 pages/block, 3 spares/die",
                  guaranteed_call_pattern="Both arms rerank this trial's same live native shortlist before the next call.")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp, ExitStack() as resources:
        image = write_corpus_image(Path(tmp), base, base_path)
        lock = resources.enter_context((args.archive / "hbf-gpu.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        endpoint = CheckedEndpoint(args.archive, frozen, "ivf", 1, 40, 24, native, None)
        resources.callback(endpoint.close)
        endpoint.base = None
        media = {}
        for name, threshold in thresholds.items():
            host = resources.enter_context(AddressMedia(args.server, image,
                (2, 2, 2720000, 20000000, 100000000, 1), threshold, bool(threshold), args.out / f"{name}.trace"))
            media[name] = ReturnedBytes(host, base)
        report.update(live_searches(args, endpoint, query, archived, truth, media, base))
        report["arms"] = {}
        for name, medium in media.items():
            host = medium.host
            host.command("DRAIN")
            ftl, physical, pool = host.counts(), host.physical_counts(), host.inventory()
            assert ftl["inflight"] == 0 and pool["live"] == 1984 and pool["reserved"] == 0
            assert pool["free"] == pool["spares"] == 12
            report["arms"][name] = dict(physical=physical, pool=pool, ftl=ftl, pages=host.requests)
    for name, threshold in thresholds.items():
        path = args.out / f"{name}.trace"
        physical, movement = trace_counts(path, threshold)
        arm = report["arms"][name]
        assert physical == arm["physical"] and movement["migration_commits"] == arm["ftl"]["refreshes"]
        if threshold:
            assert physical["peak_per_erase_epoch"] <= threshold
        arm.update(movement, threshold=threshold, headroom=bool(threshold))
        with path.open("rb") as src, gzip.open(path.with_suffix(".trace.gz"), "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
    report["wall_s"] = monotonic()-start
    (args.out / "verdict.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
