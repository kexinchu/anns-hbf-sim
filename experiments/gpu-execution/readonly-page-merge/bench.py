"""Cold, read-only 4 KiB page-cache A/B, with a CPU oracle before timing."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def read_u8bin(path, count):
    with path.open("rb") as f:
        header = np.fromfile(f, dtype="<u4", count=2)
        if len(header) != 2 or header[1] != 128 or header[0] < count:
            raise ValueError(f"{path}: expected at least {count} rows of 128 uint8 values")
        return np.fromfile(f, np.uint8, count=count * 128).reshape(count, 128)


def candidates(base, queries, width):
    # Coarse search in 16 dimensions, then exact 128D reranking on the GPU.
    # Integer arithmetic and stable ties make the frozen candidate order reproducible.
    coarse = base.reshape(-1, 16, 8).sum(axis=2, dtype=np.int32)
    projected = queries.reshape(-1, 16, 8).sum(axis=2, dtype=np.int32)
    ids = []
    for q in projected:
        delta = coarse - q
        metric = np.square(delta).sum(axis=1, dtype=np.int64)
        ids.append(np.argsort(metric, kind="stable")[:width])
    return np.array(ids, dtype=np.int32)


def reference(base, queries, ids, rows, sets):
    k = min(10, ids.shape[1])
    delta = base[rows].astype(np.int32) - queries[:, None, :]
    dist = np.square(delta).sum(axis=2, dtype=np.int64)
    top = np.take_along_axis(ids, np.lexsort((ids, dist), axis=1)[:, :k], axis=1)
    pages = rows.ravel() // 8
    probes, fills = {}, {}
    for name, sequence in (("candidate", pages), ("grouped", np.unique(pages))):
        tags = [-1] * sets
        probes[name] = np.zeros(sets, np.int32)
        fills[name] = np.zeros(sets, np.int32)
        for p in sequence:
            s = int(p % sets)
            probes[name][s] += 1
            if tags[s] != p:
                fills[name][s] += 1
                tags[s] = p
    per_query = np.concatenate([np.unique(row // 8) for row in rows])
    _, counts = np.unique(per_query, return_counts=True)
    sharing = dict(distinct_pages_shared_by_queries=int(np.count_nonzero(counts > 1)),
                   page_visits_after_per_query_dedup=len(per_query))
    return dist, top, probes, fills, sharing


class PageBatch:
    def __init__(self, lib, base, queries, ids, sets, backend, row_of_id=None):
        self.lib = lib
        self.sets = sets
        self.nq, self.width = ids.shape
        self.k = min(10, self.width)
        image = torch.from_numpy(base.astype(np.float32))
        if backend == "mapped_host":
            self.image = image.pin_memory()
            ptr = ct.c_void_p()
            status = lib.mapped_pointer(self.image.data_ptr(), ct.byref(ptr))
            if status:
                raise RuntimeError(f"cudaHostGetDevicePointer failed: {status}")
            self.source = ptr.value
        else:
            self.image = image.cuda()
            self.source = self.image.data_ptr()
        self.ids = torch.empty(ids.size, dtype=torch.int32, device="cuda")
        self.host_map = row_of_id
        self.row_map = None if row_of_id is None else torch.from_numpy(row_of_id).cuda()
        self.rows = self.ids if row_of_id is None else torch.empty_like(self.ids)
        self.queries = torch.empty((self.nq, 128), dtype=torch.float32, device="cuda")
        self.keys = torch.empty_like(self.ids)
        self.sorted_keys = torch.empty_like(self.ids)
        self.order = torch.empty_like(self.ids, dtype=torch.int64)
        self.dist = torch.empty_like(self.ids, dtype=torch.float32)
        self.probes = torch.empty(sets, dtype=torch.int32, device="cuda")
        self.fills = torch.empty_like(self.probes)
        self.top = torch.empty((self.nq, self.k), dtype=torch.int32, device="cuda")
        self.load(queries, ids)

    def load(self, queries, ids):
        self.ids.copy_(torch.from_numpy(ids.ravel()))
        self.queries.copy_(torch.from_numpy(queries.astype(np.float32)))
        self.translate()
        self.sort()

    def translate(self):
        if self.row_map is not None:
            torch.index_select(self.row_map, 0, self.ids, out=self.rows)
        torch.bitwise_right_shift(self.rows, 3, out=self.keys)

    def sort(self):
        torch.sort(self.keys, stable=True, out=(self.sorted_keys, self.order))

    def run(self, mode):
        if mode == "sort_only":
            self.sort()
            return
        self.translate()
        if mode == "grouped":
            self.sort()
        grouped = mode != "candidate"
        keys = self.sorted_keys if grouped else self.keys
        status = self.lib.run_pages(
            torch.cuda.current_stream().cuda_stream, self.source, self.queries.data_ptr(),
            self.ids.data_ptr(), self.rows.data_ptr(), keys.data_ptr(), self.order.data_ptr(), self.nq, self.width,
            self.sets, self.k, grouped, self.dist.data_ptr(), self.fills.data_ptr(),
            self.probes.data_ptr(), self.top.data_ptr())
        if status:
            raise RuntimeError(f"CUDA kernel launch failed: {status}")

    def check(self, base, queries, ids, graphs=None):
        self.load(queries, ids)
        rows = ids if self.host_map is None else self.host_map[ids]
        dist, top, probes, fills, sharing = reference(base, queries, ids, rows, self.sets)
        records = {}
        for mode in ("candidate", "grouped", "presorted"):
            # Poison outputs to catch skipped slots or stale results between policies.
            for arr in (self.dist, self.top, self.probes, self.fills):
                arr.fill_(-1)
            if graphs is None:
                self.run(mode)
            else:
                graphs[mode].replay()
            name = "candidate" if mode == "candidate" else "grouped"
            np.testing.assert_array_equal(self.dist.cpu().numpy().reshape(ids.shape), dist)
            np.testing.assert_array_equal(self.top.cpu().numpy(), top)
            np.testing.assert_array_equal(self.probes.cpu().numpy(), probes[name])
            np.testing.assert_array_equal(self.fills.cpu().numpy(), fills[name])
            records[mode] = dict(lookups=int(self.probes.sum().item()),
                                 fills=int(self.fills.sum().item()))
        return dict(policies=records, **sharing,
                    exact_distance_slots=ids.size, top_ids_checked=top.size,
                    candidates_sha256=digest(ids))

    def capture(self, mode):
        # Eliminate Python dispatch gaps between translation, sort, scores and top-k.
        self.run(mode)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.run(mode)
        return graph


def median(xs):
    return float(np.median(xs))


def summarize(checks, timings):
    paired = [t["candidate"] - t["grouped"] for t in timings]
    batch_gains = [median([t["candidate"] - t["grouped"] for t in timings if t["batch"] == b])
                   for b in range(len(checks))]
    return dict(fills={m: sum(c["policies"][m]["fills"] for c in checks)
                       for m in ("candidate", "grouped")},
                gpu_us_median={m: median([t[m] for t in timings])
                               for m in ("candidate", "grouped", "presorted", "sort_only")},
                paired_net_saved_us_median=median(paired),
                paired_net_saved_us_p10_p90=np.percentile(paired, [10, 90]).tolist(),
                per_batch_net_saved_us_median=batch_gains,
                paired_presorted_saved_us_median=median(
                    [t["candidate"] - t["presorted"] for t in timings]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--base", type=Path, help="BIGANN 128D uint8 bin, 8-byte shape header")
    p.add_argument("--queries", type=Path)
    p.add_argument("--rows", type=int, default=65536)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--sets", type=int, default=64)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if (bool(a.base) != bool(a.queries) or a.rows < a.width or a.rows % 8 or
            not 1 <= a.width <= 64 or min(a.batch, a.batches, a.repeats, a.sets) < 1 or
            a.sets & (a.sets - 1)):
        p.error("use paired data paths, whole pages, 1..64 candidates, positive sizes and power-of-two sets")
    lib = ct.CDLL(str(a.library.resolve()))
    ptr = ct.c_void_p
    lib.mapped_pointer.argtypes = [ptr, ct.POINTER(ptr)]
    lib.run_pages.argtypes = [ptr]*7 + [ct.c_int]*4 + [ct.c_bool] + [ptr]*4

    prop = torch.cuda.get_device_properties(0)
    result = dict(device=prop.name, gpu_l2_bytes=prop.L2_cache_size,
                  torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                  source_sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                 for f in ("pages.cu", "bench.py")},
                  library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),
                  parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                  fixture={}, measured={})
    toy = np.random.default_rng(41).integers(0, 250, (48, 128), dtype=np.uint8)
    toy[22] = toy[19]  # exact distance tie, ordered by ID
    toy_q = toy[[5, 9]]
    external = np.array([[41, 87, 19, 63], [87, 75, 41, 19]], dtype=np.int32)
    placement = {41: 17, 87: 19, 19: 32, 63: 47, 75: 22}
    row_map = np.full(88, -1, dtype=np.int32)
    for vector_id, row in placement.items():
        row_map[vector_id] = row
    for sets in (1, 64):
        work = PageBatch(lib, toy, toy_q, external, sets, "device", row_map)
        result["fixture"][str(sets)] = work.check(toy, toy_q, external)
    if a.base:
        base = read_u8bin(a.base, a.rows)
        queries = read_u8bin(a.queries, a.batch * a.batches)
        ids = candidates(base, queries, a.width)
        result.update(base_u8_prefix_sha256=digest(base), queries_u8_sha256=digest(queries),
                      all_candidates_sha256=digest(ids))
        def chunk(b):
            sl = slice(b*a.batch, (b+1)*a.batch)
            return queries[sl], ids[sl]
        backends = ("device", "mapped_host")
        workers = {b: PageBatch(lib, base, *chunk(0), a.sets, b) for b in backends}
        modes = ("candidate", "grouped", "presorted", "sort_only")
        pipelines = {b: {m: w.capture(m) for m in modes} for b, w in workers.items()}
        # Validate the actual captured graphs on every input before timing either backend.
        for backend, work in workers.items():
            checks = [work.check(base, *chunk(i), graphs=pipelines[backend]) for i in range(a.batches)]
            result["measured"][backend] = {"checks": checks}
        print("PASS distances, ranked top-k, per-set lookups and page fills", flush=True)
        # Identical L2 conditioning before every replay, outside the event interval.
        scrub = torch.ones(max(64 << 20, 2 * prop.L2_cache_size)//4, device="cuda")
        sink = torch.empty((), device="cuda")
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for backend, work in workers.items():
            graphs = pipelines[backend]
            samples = []
            for b in range(a.batches):
                work.load(*chunk(b))
                for graph in graphs.values():
                    graph.replay()
                torch.cuda.synchronize()
                for rep in range(a.repeats):
                    sample = dict(batch=b, repeat=rep)
                    # Rotate order by batch and trial, reverse every four trials.
                    order = modes if (rep // 4) % 2 == 0 else modes[::-1]
                    shift = (rep + b) % 4
                    for m in order[shift:] + order[:shift]:
                        torch.sum(scrub, dim=0, out=sink)
                        start.record()
                        graphs[m].replay()
                        end.record()
                        end.synchronize()
                        sample[m] = start.elapsed_time(end) * 1000
                    samples.append(sample)
            rec = result["measured"][backend]
            rec.update(samples_us=samples, summary=summarize(rec["checks"], samples))
            print(backend, rec["summary"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
