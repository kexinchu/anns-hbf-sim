"""Compare HBF vector placements with frozen LAION IVF-RaBitQ candidates."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from graph_hbf_ab import Endpoint, Media, PAGES, R, ivf_file_arrays, media_model
from hbf_bench import PAGE_BYTES, validate_candidates
from run import DIM, recall, stage

BATCHES = (4096, 1, 32, 256)
LAYOUTS = ("id", "ivf-cluster")
COUNT = 4096
PROBES = 40


def cluster_image(root, out):
    source = np.load(root / "data/base.npy", mmap_mode="r")
    counts, ids, *_ = ivf_file_arrays(root / "data/ivf1024-rabitq7.bin")
    # Keep IDs in ascending order within each list. Pack list boundaries densely.
    order = ids.copy()
    offsets = np.concatenate(([0], np.cumsum(counts, dtype="i8")))
    for first, end in zip(offsets[:-1], offsets[1:]):
        order[first:end].sort()
    slots = np.empty(len(order), dtype="u4")
    slots[order] = np.arange(len(order), dtype="u4")
    tags = np.repeat(np.arange(len(counts), dtype="u2"), counts.astype("i8"))
    assignments = tags[slots]
    np.save(out / "slot-by-id.npy", slots)
    path = out / "base-cluster.npy"
    temp = path.with_suffix(".partial.npy")
    image = np.lib.format.open_memmap(temp, mode="w+", dtype="f4", shape=source.shape)
    for first in range(0, len(order), 16384):
        load = order[first:first + 16384]
        image[first:first + len(load)] = source[load]
    image.flush()
    del image
    temp.replace(path)
    backing = np.load(path, mmap_mode="r").reshape(PAGES, 2, DIM)
    return backing, slots, assignments


def freeze(root, out, queries, warm, library):
    endpoint = Endpoint(root, out, "ivf", len(queries), PROBES, 0, library)
    try:
        dummy = Media(None, out)
        endpoint.batch(warm, dummy, True)
        observations, frozen = [], None
        for rep in range(3):
            elapsed = endpoint.upload(queries, dummy) + endpoint.select(dummy)
            observations.append(elapsed)
            if rep == 0:
                frozen = endpoint.hids.copy()
        validate_candidates(frozen, 2 * PAGES)
        np.save(out / "frozen-top256.npy", frozen)
        return frozen, observations
    finally:
        endpoint.close()


def run_batch_size(root, out, batch, query, truth, warm, placements, frozen, freeze_ps, model, library):
    endpoint = Endpoint(root, out, "ivf", batch, PROBES, 0, library)
    dummy = Media(None, out)
    n_batches = len(frozen) // batch
    try:
        endpoint.batch(warm[:batch], dummy, True)
        search = np.empty(n_batches, dtype="i8")
        if batch == COUNT:
            search[0] = int(np.median(freeze_ps))
            overlap = None
        else:
            overlap = 0
            for i, start in enumerate(range(0, COUNT, batch)):
                search[i] = endpoint.upload(query[start:start + batch], dummy) + endpoint.select(dummy)
                for live, fixed in zip(endpoint.hids, frozen[start:start + batch]):
                    overlap += np.intersect1d(live, fixed, assume_unique=True).size
            overlap /= frozen.size
        repeats = 3 if batch == COUNT else 1
        clocks = {layout: np.empty((repeats, n_batches, 4), dtype="i8") for layout in LAYOUTS}
        counts = {layout: np.empty((n_batches, 3), dtype="i8") for layout in LAYOUTS}
        answer = {}
        for rep in range(repeats):
            for layout in (LAYOUTS if rep % 2 == 0 else reversed(LAYOUTS)):
                endpoint.base, endpoint.physical_slots = placements[layout]
                model.reset(True)
                samples = [] if rep == 0 else None
                media = Media(None, out, fast=model, sample=samples, sample_all=True)
                answers = []
                for i, start in enumerate(range(0, COUNT, batch)):
                    # Upload once to restore the query buffer, which was resident when search finished.
                    endpoint.upload(query[start:start + batch], dummy)
                    endpoint.hids[:] = frozen[start:start + batch]
                    media.begin()
                    with stage(f"{layout} HBF fetch and rerank"):
                        ids, gpu, io, proxy = endpoint.rerank(media)
                    clocks[layout][rep, i] = search[i], io, gpu, proxy
                    answers.append(ids)
                    if rep == 0:
                        counts[layout][i] = media.requests, media.senses, media.repeat
                answers = np.concatenate(answers)
                if rep == 0:
                    answer[layout] = answers
                    boundaries = np.concatenate(([0], np.cumsum([len(p) for p in samples])))
                    np.savez(out / f"b{batch}-{layout}-trace.npz",
                             offsets=boundaries, pages=np.concatenate(samples).astype("u4"))
                    np.save(out / f"b{batch}-{layout}-top10.npy", answers)
                elif not np.array_equal(answers, answer[layout]):
                    raise RuntimeError(f"Replayed rerank changed for {layout} at batch {batch}")
                print(f"batch={batch} {layout} repeat={rep + 1}/{repeats}", flush=True)
        if not np.array_equal(answer["id"], answer["ivf-cluster"]):
            raise RuntimeError(f"Layouts produced different exact top-10 IDs at batch {batch}")
        result = dict(batch=batch, recall_at_10=recall(answer["id"], truth),
                      top10_identical=True, live_candidate_overlap=overlap, timings_ps={}, counters={})
        for layout in LAYOUTS:
            result["timings_ps"][layout] = clocks[layout].tolist()
            result["counters"][layout] = counts[layout].tolist()
        (out / f"b{batch}.json").write_text(json.dumps(result) + "\n")
        return result
    finally:
        endpoint.close()


def summarize(out, reports, graph_reference):
    rows = []
    for report in sorted(reports, key=lambda d: d["batch"]):
        b = report["batch"]
        counts = {k: np.array(report["counters"][k]).sum(axis=0) for k in LAYOUTS}
        clocks = {k: np.median(report["timings_ps"][k], axis=0).sum(axis=0) for k in LAYOUTS}
        old = graph_reference[b]
        for layout in LAYOUTS:
            pages, senses, repeated = counts[layout]
            search, media, rerank, proxy = clocks[layout]
            e2e = search + media + rerank
            rows.append(dict(
                batch=b, layout=layout, queries=COUNT, pages_per_query=float(pages / COUNT),
                senses_per_query=float(senses / COUNT), repeat_senses_per_query=float(repeated / COUNT),
                payload_gb_s=float(pages * PAGE_BYTES * 1000 / media),
                e2e_payload_gb_s=float(pages * PAGE_BYTES * 1000 / e2e),
                e2e_qps=float(COUNT * 1e12 / e2e),
                gpu_search_ms=float(search / 1e9),
                hbf_ms=float(media / 1e9),
                gpu_rerank_ms=float(rerank / 1e9),
                pcie_proxy_ms=float(proxy / 1e9),
                recall_at_10=report["recall_at_10"],
                graph_ref_pages_per_query=float(old["pages_per_query"]),
                graph_ref_payload_gb_s=float(
                    float(old["pages_per_query"]) * b * PAGE_BYTES / (float(old["hbf_mean_ms"]) * 1e6)),
                graph_ref_qps=float(old["closed_loop_qps"]),
            ))
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    query = np.load(a.previous / "query.npy")
    truth = np.load(a.previous / "truth.npy")
    assert len(query) == len(truth) == COUNT
    with (a.previous / "comparison.csv").open(newline="") as f:
        graph_reference = {int(row["batch"]): row for row in csv.DictReader(f)
                           if row["arm"] == "graph-rabitq"}
    cluster, slots, assignments = cluster_image(a.root, a.out)
    by_id = np.load(a.root / "data/base.npy", mmap_mode="r").reshape(PAGES, 2, DIM)
    placements = {"id": (by_id, None), "ivf-cluster": (cluster, slots)}
    warm = np.resize(np.load(a.root / "data/query.npy")[:128], query.shape)
    model, library = media_model(a.previous / "hbf_read.so"), a.previous / "native256.so"
    with (a.root / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fixed, search_ps = freeze(a.root, a.out, query, warm, library)
        labels = np.sort(assignments[fixed], axis=1)
        lists_per_query = 1 + np.count_nonzero(np.diff(labels, axis=1), axis=1)
        manifest = dict(
            queries=COUNT, candidates=R, probes=PROBES, raw_dtype="float32", page_bytes=PAGE_BYTES,
            vectors_per_page=2, queue_depth=8, banks=32, coalescing_query_group=32,
            layout="ascending IVF list, then ascending original ID; densely packed",
            frozen_top256_sha256=hashlib.sha256(fixed.tobytes()).hexdigest(),
            slot_by_id_sha256=hashlib.sha256(slots.tobytes()).hexdigest(),
            mean_lists_per_query=float(lists_per_query.mean()),
            mean_candidates_per_touched_list=float(COUNT * R / lists_per_query.sum()),
            b4096_common_search_ps=search_ps,
        )
        (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        reports = [run_batch_size(a.root, a.out, b, query, truth, warm, placements, fixed,
                                  search_ps, model, library) for b in BATCHES]
    summarize(a.out, reports, graph_reference)


if __name__ == "__main__":
    main()
