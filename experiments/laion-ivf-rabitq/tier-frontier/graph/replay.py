"""Replay original BANG publication, sorting, page conversion, ADC and rerank dependencies."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path("build/tier-frontier/graph")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "scale256/stream30"))
import media

B = 4
INVALID = 0xffffffff


def parents(path, n):
    raw = np.fromfile(path, dtype="<u4")
    start, rows = 0, []
    while start < len(raw):
        it = int(raw[start])
        start += 1
        group = raw[start:start + B*it].reshape(it, B)
        assert np.all((group < 1000000) | (group == INVALID)) and np.all(group[0] == group[0,0])
        start += it*B
        rows.append(group)
    assert len(rows) == n//B and start == len(raw)
    return rows


def kernels(path, n):
    k = np.fromfile(path, dtype="<u8").reshape(-1, 3)
    k = k[np.argsort(k[:,0], kind="stable")]
    assert (k[:,1] >= k[:,0]).all()
    ends = np.flatnonzero(k[:,2] == 8) + 1
    assert len(ends) == n//B and ends[-1] == len(k)
    return np.split(k, ends[:-1])


def ms(row):
    return int(row[1]-row[0])/1e6


def window(left, right):
    return (int(right[1])-int(left[0]))/1e6


def stages(kernel, trace):
    op = [kernel[kernel[:,2] == i] for i in range(11)]
    iters = len(trace)
    expected = [1, iters, iters, 1, iters-1, iters-1, iters-1, 1, 1, len(op[9]), iters]
    assert list(map(len, op)) == expected, (list(map(len, op)), expected)
    def pages(i):
        nodes = trace[i]
        return np.unique(nodes[nodes != INVALID] // 3).astype("i4")

    # Each fetch only becomes available after a parent is chosen. The
    # subsequent sort+merge uses previous neighbors and may overlap sense.
    # Seed is known before searching; the implementation unpacks it in init.
    gpu, published, required = [], [], []
    def add(work, spec, need):
        gpu.append(work)
        published.append(spec)
        required.append(need)
    nothing = np.empty(0, "i4")
    add(0, None, pages(0))
    # Memsets not already included in a same-stream CUDA stage. Do not
    # charge page-transfer or data-dependent CPU round trips as GPU time.
    ranges = [(op[1][0,0], op[3][0,1])]
    ranges += [(a[0], b[1]) for a,b in zip(op[4],op[5])]
    ranges += [(a[0], b[1]) for a,b in zip(op[1][1:],op[6])]
    init_ms = sum(ms(m) for m in op[9] if not any(a <= m[0] and m[1] <= b for a,b in ranges))
    work = init_ms + ms(op[10][0]) + ms(op[0][0]) + window(op[1][0], op[3][0])
    add(work, pages(1), nothing)
    for i in range(1,iters):
        add(window(op[4][i-1], op[5][i-1]), None, pages(i))
        work = ms(op[10][i]) + window(op[1][i],op[6][i-1])
        add(work, pages(i+1) if i+1 < iters else None, nothing)
    add(window(op[7][0],op[8][0]), None, nothing)
    return gpu, published, required


def software_stages(spans, cuts):
    trace = []
    traces, costs, useful_pages = [], [], []
    index = 0
    for (start,end) in spans:
        lo = index
        while index < len(cuts) and cuts[index,0] < end:
            index += 1
        rows = cuts[lo:index]
        if not len(rows) or min(rows[:,0]) < start:
            raise ValueError("cut outside request")
        assert np.all(rows[:,0] <= rows[:,1]) and np.all(rows[:,1] <= rows[:,2])
        actual = rows[:,3:].copy()
        actual[actual < 0] = INVALID
        # Every physical request in the main job is recorded. Compare host
        # scheduling with the independent CUPTI pass to detect traversal drift.
        trace.append(actual)
        w,s,d = [],[],[]
        prev = start
        for ready,sort_end,resume,*nodes in rows:
            assert ready >= prev
            pages = np.unique([node//3 for node in nodes if node >= 0]).astype("i4")
            w.extend([(ready-prev)/1e6, (sort_end-ready)/1e6])
            s.extend([pages,None])
            d.extend([[],pages])
            prev = resume
        w += [(end-prev)/1e6]; s += [None]; d += [[]]
        assert end >= prev
        traces.append((w,s,d))
        costs.append(np.sum(rows[:,2] - rows[:,1])/1e6)
        useful_pages.append(len(np.unique(actual[actual != INVALID]//3)))
    assert index == len(cuts)
    return traces,np.array(costs),np.array(useful_pages),trace


def simulate(stage_rows):
    length = max(len(w) for w,s,d in stage_rows)
    work,pub,need = [],[],[]
    for w,s,d in stage_rows:
        pads = length-len(w)
        work.append(w+[0]*pads)
        pub.append(s+[None]*pads)
        need.append(d+[[]]*pads)
    series = media.prepare(work,pub,need,incremental=True)
    out = media.isolate(series)
    t = out['service_ms']
    assert out['no_tail']
    pages = np.array([s.returns for s in series.single[(True,2**30)][2]])
    return t, np.asarray(work).sum(1), pages


def replay(L, n):
    prefix = BASE / f"L{L}"
    def p(s):
        return Path(str(prefix) + s)
    native = np.loadtxt(p(".native.timing"))
    physical = np.loadtxt(p(".emulator.timing"))
    ids = np.fromfile(p(".emulator.ids"), dtype="u8").reshape(n,10)
    control = np.fromfile(p(".native.ids"), dtype="u8").reshape(n,10)
    raw = np.load("build/laion-ivf/data/base.npy", mmap_mode="r")
    def compare_predictions(left,right):
        ranked = np.any(left!=right,axis=1)
        changed = np.any(np.sort(left,axis=1)!=np.sort(right,axis=1),axis=1)
        for a,b in zip(left[ranked],right[ranked]):
            # Native worklist and filtering use atomics; equal raw vectors
            # can have distinct IDs. Preserve the IDs used to score recall.
            if not np.array_equal(raw[a],raw[b]):
                if set(a) != set(b):
                    raise RuntimeError("non-equivalent final vector sets in two BANG executions")
        return int(ranked.sum()),int(changed.sum())
    native_rank_diffs,native_set_diffs=compare_predictions(ids,control)
    trace_parent_diffs = 0
    truth = np.load("build/laion-ivf/graph-v1/truth.npy", mmap_mode="r")[:n]
    hits = np.asarray([len(np.intersect1d(t,i)) for t,i in zip(truth,ids)])
    spans = np.fromfile(p(".emulator.spans"),dtype="i8").reshape(-1,2)
    cuts = np.fromfile(p(".emulator.cuts"),dtype="i8").reshape(-1,7)
    wall,fixture,actual_pages,trace = software_stages(spans,cuts)
    t_device = device_ms = np.full(n//B,np.nan)
    if p(".trace.ids").exists() and p(".trace.ids").stat().st_size == n*80:
        peer = parents(p(".trace.parents"),n)
        trace_parent_diffs=sum(not np.array_equal(a,b) for a,b in zip(trace,peer))
        compare_predictions(ids,np.fromfile(p(".trace.ids"),dtype="u8").reshape(n,10))
        device = kernels(p(".trace.kernels"),n)
        t_device,device_ms,device_pages = simulate([stages(k,t) for k,t in zip(device,peer)])
        np.testing.assert_array_equal(device_pages, [len(np.unique(t[t!=INVALID]//3)) for t in peer])
    t, gpu_ms, issued = simulate(wall)
    np.testing.assert_allclose(physical,gpu_ms+fixture,rtol=1.0e-5)
    np.testing.assert_array_equal(issued,actual_pages)
    assert np.all(t+1e-3 >= gpu_ms)
    np.savez_compressed(p(".summary.npz"), ids=ids,hits=hits,pages=issued,service_ms=t,gpu_ms=gpu_ms,
                       parents=np.asarray([(r!=INVALID).sum() for r in trace]),
                       rounds=np.asarray([len(r) for r in trace]), native_host_ms=native,
                       emulation_host_ms=physical, fixture_ms=fixture, device_service_ms=t_device, device_gpu_ms=device_ms)
    return dict(method="BANG-Base + HBF",size_m=1,L=L,batch=B,queries=n,recall=hits.mean()/10,
                qps=1000*n/t.sum(),mean_ms=t.mean(),p99_ms=np.percentile(t,99),
                gpu_ms=gpu_ms.mean(),hbf_wait_ms=(t-gpu_ms).mean(),pages_per_query=issued.sum()/n,
                hbf_GBs=issued.sum()*4096/(t.sum()*1e6),mean_expanded_per_query=np.mean([(r!=INVALID).sum()/B for r in trace]),
                batch_rounds=np.mean([len(r) for r in trace]),native_host_qps=1000*n/native.sum(),
                emulation_host_qps=1000*n/physical.sum(),fixture_ms=fixture.mean(),
                kernel_hbf_qps=1000*n/t_device.sum(),kernel_gpu_ms=device_ms.mean(),native_rank_diffs=native_rank_diffs,native_set_diffs=native_set_diffs,
                profiler_parent_diff_batches=trace_parent_diffs)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,default=1024)
    parser.add_argument('L',type=int,nargs='+')
    args=parser.parse_args()
    rows=[]
    for L in args.L:
        cache=BASE/f"L{L}.row.json"
        evidence=list(BASE.glob(f"L{L}.*.ids")) + list(BASE.glob(f"L{L}.emulator.cuts")) + list(BASE.glob(f"L{L}.trace.kernels"))
        if (cache.exists() and evidence and
                cache.stat().st_mtime_ns>max(p.stat().st_mtime_ns for p in [Path(__file__),*evidence])):
            row=json.loads(cache.read_text())
            assert row["queries"]==args.n
        else:
            row=replay(L,args.n)
            cache.write_text(json.dumps(row,indent=2)+"\n")
        rows.append(row)
    with (BASE/'frontier.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (BASE/'frontier_input.csv').open('w') as f:
        names=['setting','recall','qps','pages_q','wait_ms','gpu_ms','mean_ms','p99_ms']
        writer=csv.DictWriter(f,fieldnames=names)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(setting=f"L={r['L']}",recall=r['recall'],qps=r['qps'],pages_q=r['pages_per_query'],
                wait_ms=r['hbf_wait_ms'],gpu_ms=r['gpu_ms'],mean_ms=r['mean_ms'],p99_ms=r['p99_ms']))
    for row in rows:
        print(row,flush=True)
