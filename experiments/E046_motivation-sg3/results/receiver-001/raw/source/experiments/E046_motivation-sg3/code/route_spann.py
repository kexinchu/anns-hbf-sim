"""E046/T166 optional B4 calibration: original SPANN head search + device plan.

The camera-ready input page order remains frozen. Measure a new head traversal,
count query-level differences, and measure expansion separately using the
archived heads and active masks. No CPU page-count feedback is required by the
two GPU planning kernels. The archived score timing is explicitly retained.
"""
import argparse
from pathlib import Path
import sys
from hashlib import sha256

import cupy as cp
import numpy as np
from trace_spann import B, NB, N, Q, ROOT, BASE, digest

sys.path.insert(0, str(BASE.resolve()))
from spann30_query import Search, cagra


PLAN = r"""
extern "C" __global__ void plan(
    const unsigned *rank, const float *dist, int width, int p, const int *offsets,
    int4 *requests, int *total, unsigned char *active) {
    __shared__ int ids[512], lengths[512];
    const int t = threadIdx.x, n = p * 4, row = t / p, col = t % p;
    int h = -1;
    if(t < n) {
        int id = rank[row * width + col];
        float cap = dist[row * width] * 1.8f;
        if((cap <= .1f || dist[row * width + col] <= cap)
            && offsets[id+1] > offsets[id]) h = id;
        active[t] = h >= 0;
    }
    ids[t] = h;
    __syncthreads();
    bool own = h >= 0;
    for(int i=0; i<t && own; ++i) own = ids[i] != h;
    lengths[t] = own ? offsets[h+1] - offsets[h] : 0;
    __syncthreads();
    int off = 0, sum = 0;
    for(int i=0; i<n; ++i) {
        if(ids[i] < h) off += lengths[i];
        sum += lengths[i];
    }
    if(t == 0) *total = sum;
    if(t < n) requests[t] = make_int4(own ? offsets[h] : 0, lengths[t], off, row);
}
extern "C" __global__ void expand(
    const int4 *requests, int max_pages, unsigned *pages) {
    int4 req = requests[blockIdx.x];
    for(int j=threadIdx.x; j<req.y && req.z + j < max_pages; j+=blockDim.x)
        pages[req.z+j] = req.x + j;
}
"""


def events():
    return [cp.cuda.Event() for _ in range(2)]


def calibrate(src, dest, s, query, offsets, plan, expand):
    with np.load(src) as f:
        p = int(str(f["config"]).split("=")[1])
        rep = int(f["repeat"])
        cuts = f["cuts"]
        expected = f["pages"]
        score = f["score_us"]
    history = ROOT / f"staged/p{p}.npz"
    if src.parents[2].name.startswith("spann-extra"):
        history = src.parents[1] / f"p{p}.npz"
    with np.load(history) as f:
        sl = slice((rep % 2)*N, (rep % 2+1)*N)
        ranks = np.ascontiguousarray(f["selected_heads"][sl])
        active = np.ascontiguousarray(f["active"][sl])
    width = ranks.shape[1]
    assert width == max(10, p) and active.shape == (N, p)
    params, neighbors, dist = s.configure(p)
    rank_gpu = cp.asarray(ranks.reshape(NB, B, width))
    ref_dist = cp.empty_like(rank_gpu, dtype=cp.float32)
    gpu_active = cp.empty((NB, B, p), dtype=cp.uint8)
    actual_rank = cp.empty_like(rank_gpu)
    actual_dist = cp.empty_like(ref_dist)
    requests = cp.empty((B*p, 4), cp.int32)
    totals = cp.empty(NB, cp.int32)
    out = cp.empty(len(expected), cp.uint32)
    graph_events = [events() for _ in range(NB)]
    plan_events = [events() for _ in range(NB)]
    views = [(rank_gpu[i], ref_dist[i], totals[i:i+1], gpu_active[i],
              out[cuts[i]:cuts[i+1]], np.int32(cuts[i+1]-cuts[i])) for i in range(NB)]
    def replay(i):
        rank_i, d_i, total_i, mask_i, out_i, n_i = views[i]
        plan((1,), (512,), (rank_i, d_i, np.int32(width), np.int32(p), offsets,
                            requests, total_i, mask_i))
        expand((B*p,), (128,), (requests, n_i, out_i))
    def reroute(i):
        s.q.set(query[i*B:(i+1)*B])
        cagra.search(params, s.index, s.q, width, neighbors=neighbors, distances=dist,
                     resources=s.resources)
        s.head_score(((width+7)//8, B), (256,),
                     (s.hvec, s.q, neighbors, np.int32(width), dist))
        order = cp.argsort(dist, axis=1)
        return cp.take_along_axis(neighbors, order, axis=1), cp.take_along_axis(dist, order, axis=1)

    # Re-score the frozen rank IDs only for reconstructing the selection mask
    # on device. This is input preparation, the fresh graph also scores heads.
    for i in range(NB):
        s.q.set(query[i*B:(i+1)*B])
        s.head_score(((width+7)//8, B), (256,), (s.hvec, s.q, rank_gpu[i],
                                                 np.int32(width), ref_dist[i]))
    for i in range(4):
        reroute(i)
        replay(i)
    cp.cuda.Stream.null.synchronize()
    for i in range(NB):
        g, h = graph_events[i]
        a, b = plan_events[i]
        g.record()
        ids, scores = reroute(i)
        h.record()
        # For fixed service replay never remap the historical score/answer
        # timing to the pages of a new, potentially different search.
        a.record()
        replay(i)
        b.record()
        actual_rank[i] = ids
        actual_dist[i] = scores
    cp.cuda.Stream.null.synchronize()
    measured = lambda pairs: np.asarray([cp.cuda.get_elapsed_time(x, y)*1000. for x, y in pairs])
    graph_us = measured(graph_events)
    expand_us = measured(plan_events)
    fresh = actual_rank.get().reshape(N, width)
    d = actual_dist.get().reshape(N, width)
    cap = d[:, :1] * 1.8
    fresh_active = ((d[:, :p] <= cap) | (cap <= .1)) & (s.counts[fresh[:, :p]] > 0)
    differences = np.any(np.where(fresh_active, fresh[:, :p]+1, 0) !=
                         np.where(active, ranks[:, :p]+1, 0), axis=1)
    np.testing.assert_array_equal(gpu_active.get().reshape(N, p), active)
    np.testing.assert_array_equal(totals.get(), np.diff(cuts))
    np.testing.assert_array_equal(out.get(), expected)
    free, total = cp.cuda.runtime.memGetInfo()
    assert total - free < 7 * 2**30
    with (dest / src.name).open("xb") as f:
        np.savez(f, graph_us=graph_us, expand_us=expand_us, route_us=graph_us+expand_us,
                 score_us=score, base_us=graph_us+expand_us+score,
                 assignment_changes=differences.reshape(NB, B).sum(1), n=len(expected),
                 calibration_vram=total-free, trace_sha=digest(src), archive_sha=digest(history))
    print(src.stem, graph_us.mean(), expand_us.mean(), int(differences.sum()),
          len(expected), "checked GPU pages", flush=True)


def main(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    paths = sorted(src.glob("spann_*.npz"), key=lambda x: ("p035" not in x.name, x.name))
    assert paths
    query = np.load(Q)[:N]
    assert sha256(query.tobytes()).hexdigest() == "cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b"
    s = Search(ROOT, route_only=True)
    offsets = cp.asarray(s.offsets)
    mod = cp.RawModule(code=PLAN, options=("--std=c++17",))
    plan, expand = [mod.get_function(k) for k in ("plan", "expand")]
    for path in paths:
        calibrate(path, dest, s, query, offsets, plan, expand)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.src, args.dest)
