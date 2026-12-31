"""Time the two real CUDA prefixes up to their first ready HBF request group."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time
import threading

import cupy as cp
import numpy as np
from graph_hbf_ab import Endpoint,check

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def run(archive,repeat,wait_cycles):
    source=archive/'graph-v1'
    ref=np.load(source/'query.npy',mmap_mode='r')
    expected=np.load(source/'ivf-b128-i32-p40-s0-n1024-precision-native-fp32-candidates.npy',mmap_mode='r')[1]
    frontier=sorted((i*488009+586453)%1000000 for i in range(128))
    params=(1,40,24,source/'native256.so',None)
    ivf=Endpoint(archive,source,'ivf',*params)
    graph=Endpoint(archive,source,'graph-exact',*params)
    streams={n:cp.cuda.Stream(non_blocking=True) for n in ('ivf','graph')}
    # Bind the native RAFT resources to the same nonblocking stream as input/output.
    ivf.close()
    ivf.stream=streams['ivf']
    check(ivf.lib,ivf.lib.ivf_open(bytes(ivf.index),ivf.stream.ptr,ctypes.byref(ivf.handle)))
    graph.stream=streams['graph']
    ivf.hq[:]=ref[1]
    graph.hq[:]=ref[0]
    def prefix(n):
        e=ivf if n=='ivf' else graph
        s=streams[n]
        with s:
            e.q.set(e.hq,stream=s)
            if n=='ivf':
                check(e.lib,e.lib.ivf_search(e.handle,40,1,256,e.q.data.ptr,e.ids.data.ptr,e.distance.data.ptr))
                e.ids.get(out=e.hids,stream=s,blocking=False)
            else:
                e.seen.fill(-1)
                e.keys.fill(2**31-1)
                e.beam_scores.fill(cp.inf)
                e.frontier((1,),(512,),(e.graph,e.seen,e.keys,e.next_ids,np.int32(0)))
                e.next_ids.get(out=e.hnext,stream=s,blocking=False)
    delay=cp.RawKernel(r'''
    extern "C" __global__ void delay(unsigned long long ticks) {
        unsigned long long t = clock64();
        while (clock64()-t < ticks) { asm volatile(""); }
    }''','delay')
    gate_stream=cp.cuda.Stream(non_blocking=True)
    workers=ThreadPoolExecutor(max_workers=2)
    def measure(mode):
        order={'solo-ivf':['ivf'],'solo-graph':['graph'],'both':['graph','ivf'],
               'both-ivf-submit-first':['ivf','graph'],'two-host-workers':['graph','ivf'],'serial-graph-first':['graph','ivf'],
               'serial-ivf-first':['ivf','graph']}[mode]
        gate,issued=cp.cuda.Event(),cp.cuda.Event()
        starts={n:cp.cuda.Event() for n in order}
        ends={n:cp.cuda.Event() for n in order}
        # Use a short device-side start gate so host dispatch may queue the two
        # ready prefixes before the common timestamp. Its time is excluded.
        with gate_stream:
            issued.record(gate_stream)
            delay((1,),(1,),(np.uint64(wait_cycles),))
            gate.record(gate_stream)
        host_enqueue={}
        barrier=threading.Barrier(2) if mode=='two-host-workers' else None
        def submit(a):
            i,n=a
            if barrier is not None:
                cp.cuda.Device(0).use()
                barrier.wait()
            before=time.perf_counter_ns()
            s=streams[n]
            s.wait_event(gate)
            if i and mode.startswith('serial-'):s.wait_event(ends[order[i-1]])
            starts[n].record(s)
            prefix(n)
            ends[n].record(s)
            host_enqueue[n]=(time.perf_counter_ns()-before)/1000
        if barrier is None:
            for pair in enumerate(order):submit(pair)
        else:
            list(workers.map(submit,enumerate(order)))
        for e in ends.values(): e.synchronize()
        if 'ivf' in order: np.testing.assert_array_equal(np.sort(ivf.hids[0]),np.sort(expected))
        if 'graph' in order: assert sorted(map(int,graph.hnext[0]))==frontier
        def us(ev):return cp.cuda.get_elapsed_time(gate,ev)*1000
        bounds={n:[us(starts[n]),us(ends[n])] for n in order}
        overlap=0 if len(order)<2 else max(0,min(x[1] for x in bounds.values())-max(x[0] for x in bounds.values()))
        return dict(intervals_us=bounds,host_enqueue_us=host_enqueue,overlap_us=overlap,span_us=max(x[1] for x in bounds.values()),
                    gate_us=cp.cuda.get_elapsed_time(issued,gate)*1000)
    modes=['solo-ivf','solo-graph','both','both-ivf-submit-first','two-host-workers','serial-graph-first','serial-ivf-first']
    rng=random.Random(317)
    try:
        for n in ('graph','ivf'):
            for _ in range(5):prefix(n);streams[n].synchronize()
        for m in modes:measure(m)
        rows={m:[] for m in modes}
        for _ in range(repeat):
            rng.shuffle(modes)
            for m in modes:rows[m].append(measure(m))
        return dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                    runtime=cp.cuda.runtime.runtimeGetVersion(),driver=cp.cuda.runtime.driverGetVersion(),
                    native_sha256=hashlib.sha256((source/'native256.so').read_bytes()).hexdigest(),
                    graph_source_sha256=hashlib.sha256((ROOT/'experiments/laion-ivf-rabitq/graph_walk.cu').read_bytes()).hexdigest(),
                    repeats=repeat,gate_cycles=wait_cycles,cupy=cp.__version__,measurements=rows,
                    median={m:dict(span_us=float(np.median([r['span_us'] for r in readings])),
                             overlap_us=float(np.median([r['overlap_us'] for r in readings])),
                             ready_us={n:float(np.median([r['intervals_us'][n][1] for r in readings]))
                                       for n in readings[0]['intervals_us']}) for m,readings in rows.items()})
    finally:
        workers.shutdown()
        ivf.close()
        graph.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ROOT/'build/laion-ivf')
    p.add_argument('--out',type=Path,default=HERE/'cuda-prefix.json')
    p.add_argument('--repeats',type=int,default=31)
    p.add_argument('--gate-cycles',type=int,default=5_000_000)
    args=p.parse_args()
    with (args.archive/'hbf-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=run(args.archive,args.repeats,args.gate_cycles)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['device'],result['median'])
