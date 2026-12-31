"""Cross independent or partner-aware routing with the number of queries sharing a GPU load."""
import argparse
import fcntl
import json
from pathlib import Path

import cupy as cp
import numpy as np

from batch_joint_probes import CEILING, FIXED, costs, fit_gains, predict_gains, route
from batch_probe_price_events import choose_events
from batch_shared_probes import BATCH, BOOTSTRAP_SEED, read_geometry, sha
from batch_shared_probes_cuda import KERNEL, check_scores


POLICIES = ("independent", "single_sponsor")
EXECUTORS = (("query", 1), ("tile", 1), ("tile", 2), ("tile", 32))
ORDER_SEED = 13907


def make_launch(top, selected, sizes, device_starts, order, width):
    masks = np.zeros(len(sizes), dtype=np.uint32)
    for q, cells in enumerate(top):
        masks[cells[selected[q]]] |= np.uint32(1 << q)
    counts = np.bitwise_count(masks).astype(np.int32)
    begins = np.r_[0, np.cumsum(sizes * counts)].astype(np.int32)
    tile_cells, tile_rows, tile_masks, tile_offsets = [], [], [], []
    row_visits = 0
    for cell in np.flatnonzero(masks):
        size = int(sizes[cell])
        queries = [q for q in range(BATCH) if int(masks[cell]) & (1 << q)]
        groups = [queries[i:i+width] for i in range(0, len(queries), width)]
        group_masks = [sum(1 << q for q in group) for group in groups]
        offsets = begins[cell] + np.arange(len(groups)) * width * size
        tile_count = (size + 7) // 8
        # Keep blocks for the same eight vectors adjacent, including when each
        # participant takes its own load. All arms retain the hardware caches.
        tile_cells.append(np.full(tile_count * len(groups), cell))
        tile_rows.append(np.repeat(8 * np.arange(tile_count), len(groups)))
        tile_masks.append(np.tile(group_masks, tile_count))
        tile_offsets.append(np.tile(offsets, tile_count))
        row_visits += len(groups) * size
    metadata = [
        np.concatenate(values).astype(dtype)
        for values, dtype in ((tile_cells, "i4"), (tile_rows, "i4"),
                              (tile_masks, "u4"), (tile_offsets, "i4"))]
    if order == "query":
        assert width == 1
        # One set bit identifies the query. Stable order retains the original
        # ascending list and vector-tile order within each individual query.
        sort_order = np.argsort(metadata[2], kind="stable")
        metadata = [column[sort_order] for column in metadata]
    cells, rows, group_masks, offsets = map(cp.asarray, metadata)
    scores = cp.empty(int(begins[-1]), dtype=cp.float32)
    return ((len(cells),), (cells, rows, device_starts, group_masks, offsets, scores),
            masks, begins, int(row_visits))


def measure(root, repeats):
    sizes, rotation, centers, labels = read_geometry(root)
    paths = ("graph-v1/query.npy", "graph-v1/truth.npy", "data/query.npy", "data/truth.npy",
             "layout-v1/base-cluster.npy", "layout-v1/slot-by-id.npy", "data/ivf1024-rabitq7.bin")
    train, train_truth, queries, truth, base, slots = [
        np.load(root / p, mmap_mode="r") for p in paths[:6]]
    train_cells, train_gaps = route(train, rotation, centers)
    model = fit_gains(train_gaps, (train_cells[:, :, None] == labels[train_truth][:, None, :]).sum(2))
    cells, gaps = route(queries, rotation, centers)
    gains = predict_gains(model, gaps)
    starts = np.r_[0, sizes.cumsum()].astype("i4")
    by_slot = np.argsort(slots)
    device_base, device_starts = cp.asarray(base), cp.asarray(starts)
    kernel = cp.RawKernel(KERNEL, "scan", options=("--std=c++11", "-DPER_TILE_GROUP"))
    kernel.compile()
    stream = cp.cuda.get_current_stream()
    rng = np.random.default_rng(ORDER_SEED)
    records = []
    for begin in range(0, len(queries), BATCH):
        rows = slice(begin, begin + BATCH)
        top, query = cells[rows], queries[rows]
        query_dev = cp.asarray(query)
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, top.shape)
        budget = costs(fixed, top, sizes)[2]
        launches, batch, decisions = [], [], []
        for policy in POLICIES:
            selected = choose_events(policy, top, gains[rows], sizes, budget)[0]
            loaded, scored, bill = costs(selected, top, sizes)
            assert bill <= budget
            for order, width in EXECUTORS:
                launch = make_launch(top, selected, sizes, device_starts, order, width)
                assert (width != 1 or launch[-1] == scored) and (width != BATCH or launch[-1] == loaded)
                launches.append(launch)
                batch.append(dict(policy=policy, order=order, width=width, row_visits=launch[-1], loaded=loaded,
                                  scored=scored, bill=bill, ms=[]))
            decisions.append(selected)

        def run(index):
            grid, args, _, _, _ = launches[index]
            kernel(grid, (256,), (device_base, query_dev) + args)

        for index in list(range(len(launches))) + list(reversed(range(len(launches)))):
            run(index)
        stream.synchronize()
        for _ in range(repeats):
            for index in rng.permutation(len(launches)):
                start, end = cp.cuda.Event(), cp.cuda.Event()
                start.record()
                run(index)
                end.record()
                end.synchronize()
                batch[index]["ms"].append(float(cp.cuda.get_elapsed_time(start, end)))
        target = (top[:, :, None] == labels[truth[rows]][:, None, :]).sum(2)
        per_query = []
        for j, selected in enumerate(decisions):
            first = j * len(EXECUTORS)
            _, args, masks, begins, _ = launches[first]
            ref = args[-1].get()
            hits = check_scores(ref, masks, begins, starts, by_slot, truth[rows], query, base)
            counts = (selected * target).sum(1)
            assert hits == int(counts.sum())
            for i in range(first + 1, first + len(EXECUTORS)):
                np.testing.assert_array_equal(ref.view("u4"), launches[i][1][-1].get().view("u4"))
            per_query.append(counts.tolist())
        records.append(dict(first_query=begin, arms=batch, hits=per_query))

    times = np.array([[np.median(arm["ms"]) for arm in row["arms"]] for row in records])
    times = times.reshape(len(records), len(POLICIES), len(EXECUTORS))
    # For each batch, compare the cost of changing the routing under each
    # executor. Negative interaction means reuse favors the partner-aware plan.
    routing_delta = times[:, 1] - times[:, 0]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(records), size=(4000, len(records)))
    interactions = {}
    for label, start, end in (("tile_order_at_width_1", 0, 1), ("width_32_at_tile_order", 1, 3)):
        delta = routing_delta[:, end] - routing_delta[:, start]
        interactions[label] = dict(ms=float(delta.mean()),
                                   ci95=np.quantile(delta[draws].mean(1), (.025, .975)).tolist())
    counts = np.concatenate([np.array(record["hits"]) for record in records], axis=1)
    delta = counts[1] - counts[0]
    return dict(policies=POLICIES, executors=EXECUTORS, repeats=repeats, batch=BATCH, order_seed=ORDER_SEED,
                bootstrap_seed=BOOTSTRAP_SEED, device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), inputs={p:sha(root/p) for p in paths},
                mean_batch_median_ms=times.mean(0).tolist(), hits=counts.sum(1).tolist(),
                improved=int((delta>0).sum()), worsened=int((delta<0).sum()), unchanged=int((delta==0).sum()),
                routing_delta_ms=routing_delta.mean(0).tolist(),
                routing_delta_ms_ci95=np.quantile(routing_delta[draws].mean(1), (.025, .975), axis=0).T.tolist(),
                interactions=interactions,
                records=records,
                scope="FP32 CUDA scan and score write only. Same kernel, "
                      "output layout, proxy budgets and batches; hardware cache is available for all widths. "
                      "Row visits count requested warp vector loads, not DRAM transactions. No arrival or P99.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two timing repetitions are required")
    with (args.archive / "hbf-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = measure(args.archive, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
