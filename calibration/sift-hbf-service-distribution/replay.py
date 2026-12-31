"""Causal SIFT1M page reads across a persistent HBF service and a fixed query sample."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIFT = Path("/home/kexin/DAC-2027-archive-20261211/data/sift")
BUILD = ROOT / "build/hbf-ftl-audit"
PIN = "f0146013d1106bddcbbc51ee9d1c0b2df721688d8c51621cf5d00cfd6dad421d"
spec = importlib.util.spec_from_file_location("sift_reference", HERE.parent / "sift-hbf/replay.py")
sift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sift)
SEED = 20261212
TIMING = (1, 1, 2_720_000, 75_000_000, 2_000_000_000, 3)


def run(args):
    binary_hash = sift.sha256(args.server)
    assert binary_hash == args.expect_server_sha256
    image = (args.scratch / "full.pages", args.scratch / "full.payload")
    inputs = json.loads((args.scratch / "metadata.json").read_text())
    assert sift.sha256(image[1]) == inputs["base_payload_sha256"]
    if args.mode == "graph":
        assert sift.sha256(args.data / "index/sift") == inputs["data_sha256"]["index/sift"]
    meta = sift.rpath(args.data, args.scratch)[args.mode]
    search = sift.ivf if args.mode == "ivf" else sift.graph_search
    vectors = sift.vec_file(args.data / "sift_base.fvecs", 128, "<f4")
    queries = sift.vec_file(args.data / "sift_query.fvecs", 128, "<f4")
    truth = sift.vec_file(args.data / "sift_groundtruth.ivecs", 100, "<i4")
    # Fix the entire sequence so a shorter debugging run is its exact prefix.
    qids = np.random.default_rng(SEED).permutation(len(queries))[:args.queries]
    if args.reverse:
        qids = qids[::-1]
    seq = "reverse" if args.reverse else "forward"
    name = f"{args.mode}-{seq}-s{args.stacks}-x{args.threshold}"
    options = ("--ocp-512gib", "--hbm-stacks", args.stacks)
    results = []
    started = time.monotonic()
    with sift.AddressMedia(args.server, image, TIMING, args.threshold, bool(args.threshold),
                           None, options=options, frames=64) as media:
        pool_start = media.inventory()
        previous = media.counts()
        for qid in qids.tolist():
            query = queries[qid]
            reference_groups = []

            def resident(ids):
                reference_groups.append(ids.copy())
                return sift.score(vectors[ids], query)

            expected_answer, expected_details = search(query, meta, resident)
            groups = []
            contents = hashlib.sha256()
            begin = media.now

            def fetch(ids):
                assert np.array_equal(ids, reference_groups[len(groups)])
                pages = np.unique(ids // 8)
                offered = media.now
                returned = media.fetch_pages(pages.tolist(), 0, sift.PAGE)
                contents.update(struct.pack("<I", len(pages)))
                for page in pages.tolist():
                    data = returned[page]
                    assert data == vectors[page * 8:page * 8 + 8].tobytes()
                    contents.update(struct.pack("<I", page))
                    contents.update(data)
                group_digest = sift.ids_digest(ids)
                groups.append([len(pages), media.now - offered, group_digest])
                rows = np.stack([np.frombuffer(returned[int(i) // 8], "<f4", 128, (int(i) % 8) * 512)
                                 for i in ids])
                return sift.score(rows, query)

            answer, details = search(query, meta, fetch)
            assert answer == expected_answer and details == expected_details and len(groups) == len(reference_groups)
            counts = media.counts()
            duration = media.now - begin
            assert duration == sum(g[1] for g in groups)
            results.append(dict(qid=qid, answer=answer, official_hits=len(set(answer) & set(truth[qid, :10])),
                                pages=sum(g[0] for g in groups), duration_ps=duration,
                                frontier=groups, payload_sha256=contents.hexdigest(),
                                inflight_begin=previous["inflight"], inflight_end=counts["inflight"],
                                commits=counts["refreshes"] - previous["refreshes"],
                                migration_programs=counts["programs"] - previous["programs"]))
            previous = counts
            if len(results) % 32 == 0:
                print(name, len(results), "queries", round(time.monotonic() - started, 1), "s wall", flush=True)
        query_end = media.now
        media.command("DRAIN")
        final = media.counts()
        rd = media.physical_counts()
        pool_end = media.inventory()
        media.send("HBM-STAGE")
        stage = media.receive()
    assert stage[0] == "HBM-STAGE" and int(stage[1]) == args.stacks
    stacks, channels, pseudochannels, burst_bytes, interleave, capacity = map(int, stage[1:7])
    assert len(stage) == 7 + 2 * stacks * channels * pseudochannels
    assert burst_bytes == 32 and sift.PAGE % burst_bytes == 0
    lane_bursts = list(map(int, stage[7::2]))
    lane_busy_ps = list(map(int, stage[8::2]))
    assert all((n > 0) == (t > 0) for n,t in zip(lane_bursts, lane_busy_ps, strict=True))
    bursts = sum(lane_bursts)
    total_pages = sum(r["pages"] for r in results)
    # Foreground returns and successful copy reads each fill then drain an entire
    # staging frame. Physical NAND senses count another resource and may coalesce.
    per_page = 2 * (sift.PAGE // burst_bytes)
    demand_bursts = total_pages * per_page
    migration_bursts = final["copy_reads"] * per_page
    assert not final["inflight"] and final["copy_reads"] == final["programs"]
    assert rd["copy_senses"] == final["copy_senses"]
    assert rd["total_senses"] == rd["demand_senses"] + rd["copy_senses"]
    assert bursts == demand_bursts + migration_bursts, (name, bursts, demand_bursts, migration_bursts)
    staging = dict(stacks=stacks, channels_per_stack=channels, pseudochannels_per_channel=pseudochannels,
                   burst_bytes=burst_bytes, interleave_bytes=interleave, capacity_bytes=capacity,
                   per_lane_bursts=lane_bursts, per_lane_busy_ps=lane_busy_ps,
                   demand_bursts=demand_bursts, migration_bursts=migration_bursts)
    assert not final["inflight"] and pool_end["reserved"] == 0
    assert final["refreshes"] >= sum(r["commits"] for r in results)
    assert rd["senses_above_x"] == 0
    if args.threshold:
        assert rd["peak_per_erase_epoch"] <= args.threshold
    else:
        assert final["refreshes"] == 0
    out = dict(mode=args.mode, ordering=seq, threshold=args.threshold, stacks=args.stacks,
               query_seed=SEED, server_sha256=binary_hash, inputs=inputs, init_pool=pool_start, final_pool=pool_end,
               query_end_ps=query_end, drained_ps=media.now, media_timing=TIMING, frames=64,
               hbm_bursts=bursts, hbm_stage=staging, physical=rd, ftl=final, queries=results)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (name + ".json")
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    temp.replace(path)
    print(name, "finished", len(results), "queries", final["refreshes"], "refreshes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ivf", "graph"))
    p.add_argument("--stacks", type=int, choices=(1, 2), default=1)
    p.add_argument("--threshold", type=int, choices=(0, 336), default=0)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--queries", type=int, default=128)
    p.add_argument("--data", type=Path, default=SIFT)
    p.add_argument("--scratch", type=Path, default=BUILD / "sift-1m-check")
    p.add_argument("--server", type=Path, default=BUILD / "rolling_page_server-staging-f0146013")
    p.add_argument("--expect-server-sha256", default=PIN, help="Verify the explicitly selected simulator build before opening its image.")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    if not 1 <= args.queries <= 10000:
        p.error("queries must be between one and the full 10000")
    run(args)
