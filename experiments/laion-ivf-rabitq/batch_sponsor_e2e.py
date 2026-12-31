"""B32 service time from available host queries to ordered host top-10 IDs, with online planning."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from batch_joint_probes import CEILING, FIXED, choose, costs, fit_gains, predict_gains, route
from batch_shared_probes import BATCH, BOOTSTRAP_SEED, read_geometry, sha
from batch_shared_probes_cuda import KERNEL, plan
from batch_probe_price_events import choose_events

POLICIES = ('independent', 'single_sponsor')
ORDER_SEED = 68791
TOP10 = r"""
extern "C" __global__
void top10(const float *scores, const int *by_slot, const int *starts, const unsigned int *masks,
           const int *begins, const int *selected, int width, unsigned int *out) {
    const int q = blockIdx.x;
    const int t = threadIdx.x;
    unsigned long long best[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) best[k] = ~0ULL;
    for (int r = 0; r < width; ++r) {
        const int cell = selected[q * width + r];
        if (cell < 0) continue;
        const int size = starts[cell + 1] - starts[cell];
        const int preceding = __popc(masks[cell] & ((1u << q) - 1u));
        const int base = begins[cell] + preceding * size;
        for (int i = t; i < size; i += blockDim.x) {
            unsigned int id = by_slot[starts[cell] + i];
            unsigned long long key = ((unsigned long long)__float_as_uint(scores[base+i]) << 32) | id;
            // Squared distances are finite and nonnegative, so IEEE float bits
            // sort by distance. The lower word breaks ties by original ID.
            if (key >= best[9]) continue;
            int k = 9;
            while (k > 0 && best[k-1] > key) { best[k] = best[k-1]; --k; }
            best[k] = key;
        }
    }
    __shared__ unsigned long long scratch[256];
    int head = 0;
    for (int k = 0; k < 10; ++k) {
        const unsigned long long local = best[head];
        scratch[t] = local;
        __syncthreads();
        for (int stride = 128; stride; stride /= 2) {
            if (t < stride && scratch[t+stride] < scratch[t]) scratch[t] = scratch[t+stride];
            __syncthreads();
        }
        const unsigned long long winner = scratch[0];
        if (t == 0) out[q*10+k] = (unsigned int)winner;
        if (winner == local) ++head;
        __syncthreads();
    }
}
"""


def cpu_verify(data, top, selection, masks, begins, starts, by_slot, result):
    scores = data[-1].get()
    for q in range(BATCH):
        distances, ids = [], []
        for cell in top[q][selection[q]]:
            width = starts[cell+1]-starts[cell]
            offset = begins[cell] + (int(masks[cell]) & ((1 << q)-1)).bit_count()*width
            distances.append(scores[offset:offset+width])
            ids.append(by_slot[starts[cell]:starts[cell+1]])
        ds, ix = np.concatenate(distances), np.concatenate(ids)
        expect = ix[np.lexsort((ix, ds))[:10]]
        np.testing.assert_array_equal(expect, result[q])


def run(args, benchmark=None):
    sizes, rotation, centers, labels = read_geometry(args.archive)
    files = ('graph-v1/query.npy','graph-v1/truth.npy','data/query.npy','data/truth.npy',
             'layout-v1/base-cluster.npy','layout-v1/slot-by-id.npy','data/ivf1024-rabitq7.bin')
    hashes = {f:sha(args.archive/f) for f in files}
    train, train_truth, q, truth, base, slots = [np.load(args.archive/f,mmap_mode='r') for f in files[:6]]
    train_top, train_gaps = route(train, rotation, centers)
    model = fit_gains(train_gaps,(train_top[:,:,None]==labels[train_truth][:,None,:]).sum(2))
    starts = np.r_[0,sizes.cumsum()].astype('i4')
    by_slot = np.argsort(slots).astype('i4')
    gpu_base, gpu_ids = cp.asarray(base), cp.asarray(by_slot)
    scan = cp.RawKernel(KERNEL, 'scan', options=('--std=c++11',))
    select = cp.RawKernel(TOP10, 'top10', options=('--std=c++11',))
    scan.compile()
    select.compile()
    cp.cuda.get_current_stream().synchronize()
    queries = np.array(q,order='C')  # host query input is ready before each timed call

    make_selection = choose_events if args.planner == "sorted" else choose

    def search(query, policy, validate=False, multiplier=1.0, audit=None):
        t0 = perf_counter_ns()
        top, gaps = route(query, rotation, centers)
        gains = predict_gains(model, gaps)
        fixed = np.broadcast_to(np.arange(CEILING)<FIXED, top.shape)
        budget = multiplier*costs(fixed, top, sizes)[2]
        t1 = perf_counter_ns()
        eligible, _, _ = make_selection(policy, top, gains, sizes, budget)
        t2 = perf_counter_ns()
        grid, data, masks, begins = plan(top, eligible, sizes, starts)
        query_dev = cp.asarray(query)
        selected = cp.asarray(np.where(eligible,top,-1).astype('i4'))
        result = cp.empty((BATCH,10),dtype='u4')
        scan((grid,),(256,),(gpu_base,query_dev)+data)
        _,_,d_starts,d_masks,d_begins,scores = data
        select((BATCH,),(256,),(scores,gpu_ids,d_starts,d_masks,d_begins,selected,np.int32(CEILING),result))
        host_ids = result.get()
        t3 = perf_counter_ns()
        if validate:
            cpu_verify(data,top,eligible,masks,begins,starts,by_slot,host_ids)
        if audit is not None:
            loaded, scored, actual = costs(eligible,top,sizes)
            assert actual <= budget and int(begins[-1]) == scored and sizes[masks!=0].sum() == loaded
            old_mask, _, _ = choose(policy,top,gains,sizes,budget)
            np.testing.assert_array_equal(eligible,old_mask)
            audit.update(budget=float(budget), actual=float(actual), loaded=loaded, scored=scored)
        durations = dict(total=(t3-t0)/1e6, route_gain_budget=(t1-t0)/1e6, choose=(t2-t1)/1e6,
                         metadata_gpu_return=(t3-t2)/1e6)
        return host_ids, durations

    if args.iso_recall or benchmark is not None:
        if benchmark is None:
            from batch_sponsor_iso_recall import run_curve as benchmark
        report = benchmark(search,queries,truth,train,args.repeats)
        report.update(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), inputs=hashes,
                      planner=args.planner, cuda=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__,
                      openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS'))
        return report
    # Warm the BLAS, CuPy pools and both complete pipelines on training queries.
    for policy in POLICIES:
        search(np.ascontiguousarray(train[:BATCH]),policy,validate=True)
    rng = np.random.default_rng(ORDER_SEED)
    records = []
    for b in range(len(queries)//BATCH):
        rows = slice(b*BATCH,(b+1)*BATCH)
        group = queries[rows]
        seen = {}
        record = {policy:dict(times_ms=[]) for policy in POLICIES}
        for rep in range(args.repeats):
            for i in rng.permutation(len(POLICIES)):
                policy = POLICIES[i]
                got,ms = search(group,policy)
                record[policy]['times_ms'].append(ms)
                if rep == 0:
                    seen[policy] = got
                    record[policy]['hits'] = int((got[:,:,None]==truth[rows,None,:]).any(2).sum())
                    record[policy]['ordered_host_u32_ids_sha256'] = hashlib.sha256(got.tobytes()).hexdigest()
                else:
                    np.testing.assert_array_equal(got,seen[policy])
        records.append(record)
    # Auditing uses no test labels, policy plans, or validation transfers in the timed path.
    verify_rng = np.random.default_rng(8601)
    checks = sorted(map(int,verify_rng.choice(len(records),size=4,replace=False)))
    for b in checks:
        for policy in POLICIES:
            got,_ = search(queries[b*BATCH:(b+1)*BATCH],policy,validate=True)
            assert hashlib.sha256(got.tobytes()).hexdigest() == records[b][policy]['ordered_host_u32_ids_sha256']
    # Post-timing equivalence is stricter than equality of accuracy. Compare
    # every optional and mandatory decision as well as list-opening statistics.
    comparison = []
    if args.planner == 'sorted':
        for b in range(len(records)):
            top, gaps = route(queries[b*BATCH:(b+1)*BATCH], rotation, centers)
            gains = predict_gains(model, gaps)
            fixed = np.broadcast_to(np.arange(CEILING)<FIXED, top.shape)
            budget = costs(fixed, top, sizes)[2]
            result = {}
            for policy in POLICIES:
                detail = {}
                mask, new, pooled = choose_events(policy,top,gains,sizes,budget,diagnostics=detail)
                ref, ref_new, ref_pooled = choose(policy,top,gains,sizes,budget)
                mismatches = np.argwhere(mask != ref)
                detail.update(different_pairs=mismatches.tolist(), same_opening_counts=(new,pooled)==(ref_new,ref_pooled),
                              selected=int(mask.sum()), sha256=hashlib.sha256(mask.tobytes()).hexdigest())
                assert not mismatches.size and detail['same_opening_counts'], (b,policy,detail)
                result[policy] = detail
            comparison.append(result)
    reference = json.loads(args.reference.read_text())
    for b,record in enumerate(records):
        for policy in POLICIES:
            expected = round(reference['batches'][policy][b][0]*BATCH*10)
            assert record[policy]['hits'] == expected
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(len(records),size=(4000,len(records)))
    summary = {}
    for stage in ('total','route_gain_budget','choose','metadata_gpu_return'):
        data = np.array([[np.median([run[stage] for run in r[k]['times_ms']]) for k in POLICIES] for r in records])
        avg = data.mean(0)
        boot = data[samples].mean(1)
        summary[stage] = dict(mean_batch_median_ms=dict(zip(POLICIES,avg.tolist())),
                              sponsor_over_independent=float(avg[1]/avg[0]),
                              paired_ratio_95=np.quantile(boot[:,1]/boot[:,0],(.025,.975)).tolist(),
                              paired_delta_ms=float(avg[1]-avg[0]),
                              paired_delta_ms_95=np.quantile(boot[:,1]-boot[:,0],(.025,.975)).tolist())
    return dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), cupy=cp.__version__,
        cuda=cp.cuda.runtime.runtimeGetVersion(), openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
        batch_size=BATCH, batches=len(records), repeats=args.repeats, order_seed=ORDER_SEED,
        planner=args.planner, all_batch_vs_bisection=comparison,
        bootstrap_seed=BOOTSTRAP_SEED, validated_cpu_sort_batches=checks,
        hits={p:sum(r[p]['hits'] for r in records) for p in POLICIES},
        notes=['Host wall time from a ready group of 32 queries to 32x10 host uint32 IDs, archive order. '
               'No queued arrivals, batch assembly, service P99, index loading, model training or CUDA compilation.',
               'Each call computes native CPU centroid routing, gain estimation, fixed-10 reference bill and the selected '
               'Python planner from its 32 host queries. No test plan or nearest-centroid list is cached.',
               'Both paths use the same online tile/mask construction, query and metadata transfer, GPU exact FP32 '
               'scan, lexicographic GPU top-10 and synchronous host ID copy. Full FP32 base and slot->ID are resident.',
               'Within each repeat the two policies run in randomized order. Intervals resample all 32 archive batches '
               'as paired blocks. All test runs verify identical IDs across repeats and hits against the archived reference.'],
        inputs=hashes, reference_sha256=sha(args.reference), measurements=summary, records=records)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('reference',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--iso-recall',action='store_true',help='interleave both policies at four frozen budgets, target 94.3%')
    p.add_argument('--planner',choices=('bisection','sorted'),default='bisection')
    args=p.parse_args()
    if args.iso_recall and args.planner != 'sorted':
        p.error('--iso-recall requires --planner sorted')
    if args.repeats<2:
        p.error('--repeats must be at least 2')
    with (args.archive/'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        report=run(args)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
