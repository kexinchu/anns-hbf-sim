"""Pair host and GPU page publishers on one native two-stage IVF–RaBitQ search."""
import argparse
import csv
import ctypes
import hashlib
import json
import mmap
import subprocess
from pathlib import Path
import sys
from time import perf_counter_ns

import cupy as cp
import numpy as np

from pages import PageQueue

ROOT = Path(__file__).resolve().parents[3]
IVF = ROOT / "experiments/laion-ivf-rabitq"
sys.path[:0] = [str(IVF / "scale256"), str(IVF / "scale"), str(IVF)]
from bench import Bench
from spill import Spill

BATCH = 4
SHORT = 512
FINAL = 256
TOP = 10
ROWS = 30_000_000
HOT = 6_500_000
RAW_PAGES = ROWS // 4
POLICIES = ("host", "native_host", "device", "device_span")
ARCHIVE = ROOT / "build/tier-frontier/ivf/warm30m/30m.p350.w256.n1024.npz"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def pinned(shape, dtype):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.ndarray(shape, dtype=dtype, buffer=cp.cuda.alloc_pinned_memory(size))


class HostPublisher:
    """Paired NumPy planner; submit identical descriptor fields into the same GPU queue."""
    def __init__(self, slots, rows_per_page, first_cold, base, native):
        self.width = rows_per_page
        self.first = first_cold
        self.base = base
        self.ids = pinned(slots, np.int64)
        self.loc = pinned(slots, np.int32)
        self.desc = pinned((slots, 4), np.int32)
        self.bell = pinned(2, np.int32)
        self.native = native
        self.scratch = np.empty(2*slots, dtype=np.uint64)

    def numpy_plan(self, epoch):
        cold = self.ids >= self.first
        rows = self.ids[cold]
        pages, inverse = np.unique(rows // self.width, return_inverse=True)
        n = len(pages)
        offsets = rows % self.width
        self.loc.fill(0)
        self.loc[cold] = inverse * self.width + offsets
        d = self.desc[:n]
        d[:, 0] = pages + self.base
        d[:, 1] = np.arange(n, dtype=np.int32)
        d[:, 2] = 0
        np.bitwise_or.at(d[:, 2], inverse, 1 << offsets)
        d[:, 3] = epoch
        return n

    def submit(self, q, ids, epoch, native):
        ids.reshape(-1).get(out=self.ids)
        if native:
            n = self.native(self.ids.ctypes.data, len(self.ids), self.width, self.first, self.base,
                            ROWS, epoch, self.scratch.ctypes.data, self.loc.ctypes.data,
                            self.desc.ctypes.data)
            if n < 0:
                raise ValueError(f"native publisher rejected input ({n})")
        else:
            n = self.numpy_plan(epoch)
        self.bell[:] = (n, epoch)
        q.status.fill(0)
        q.slot.set(self.loc)
        if n:
            q.desc[:n].set(self.desc[:n])
        q.bell.set(self.bell)


class Fixture:
    """Preload real page bytes off-clock. Input keys describe backing storage, not submitted I/O."""
    def __init__(self, source, width, first, base):
        self.source = source
        self.aio = None
        self.width = width
        self.first = first
        self.base = base
        # An exact row must be among the SHORT candidates, even before long-code decoding.
        self.keys_gpu = cp.empty(BATCH * SHORT, dtype="i4")
        self.bytes_gpu = cp.empty((BATCH * SHORT, 4096), dtype="u1")

    def load(self, ids):
        local = np.unique(ids[ids >= self.first] // self.width)
        self.keys = (local + self.base).astype("i4")
        if self.aio is None:
            self.data = np.ascontiguousarray(self.source[local]).view("u1").reshape(len(local), 4096)
        else:
            self.data = self.aio.read(local)
        self.n = len(local)
        if self.n:
            self.keys_gpu[:self.n].set(self.keys)
            self.bytes_gpu[:self.n].set(self.data)

    def fetch(self, queue, stage, epoch, span):
        queue.fetch(self.keys_gpu[:self.n], self.bytes_gpu[:self.n], stage, epoch, span=span)

    def audit(self, q, stage, ids, epoch, span):
        status = int(q.status.get()[0])
        count, stamp = q.bell.get().tolist()
        if status or stamp != epoch or not 0 <= count <= len(q.desc):
            raise ValueError(f"bad completion status/count/epoch {status}/{count}/{stamp}")
        np.testing.assert_array_equal(q.completed[:count].get(), epoch)
        d = q.desc[:count].get()
        loc = q.slot.get().reshape(ids.shape)
        cold = ids >= self.first
        rows = ids[cold]
        expected, inv = np.unique(rows // self.width + self.base, return_inverse=True)
        np.testing.assert_array_equal(d[:, 0], expected)
        np.testing.assert_array_equal(d[:, 1], np.arange(count))
        np.testing.assert_array_equal(d[:, 3], epoch)
        np.testing.assert_array_equal(loc[cold], inv*self.width + rows % self.width)
        np.testing.assert_array_equal(loc[~cold], 0)
        mask = np.zeros(count, np.int32)
        np.bitwise_or.at(mask, inv, 1 << (rows % self.width))
        np.testing.assert_array_equal(d[:, 2], mask)
        backing = np.searchsorted(self.keys, expected)
        np.testing.assert_array_equal(self.keys[backing], expected)
        # An interval includes interior unused rows. Every transferred byte must
        # equal its original payload. Exterior rows retain the pre-run poison.
        wanted = (mask[:,None] & (1 << np.arange(self.width))) != 0
        active = np.cumsum(wanted,axis=1) > 0
        active &= (np.cumsum(wanted[:,::-1],axis=1) > 0)[:,::-1]
        if not span:
            active[:] = True
        landed = stage[:count].get().reshape(count,self.width,4096//self.width)
        reference = self.data[backing].reshape(landed.shape)
        np.testing.assert_array_equal(landed[active],reference[active])
        np.testing.assert_array_equal(landed[~active],0xAD)
        return d, int(active.sum())*(4096//self.width)


def decode(ep, ids, slots, stage):
    # Same GPU arithmetic and order as Spill.search after the cold-page dependency.
    q = ep.gq[:BATCH]
    u = q @ ep.rot
    sc = cp.maximum(cp.max(cp.abs(u), axis=1) / cp.float32(127.), cp.float32(1e-12))
    packed = cp.rint(u/sc[:, None]).astype("i1").view("i4")
    dc = ep.norm[None, :] - 2*(u @ ep.cent.T)
    estimates = cp.empty(ids.shape, dtype="f4")
    ep.decoder(((SHORT+3)//4, BATCH), (128,), (
        ids, slots, ep.hot, stage, u, packed, sc, dc, np.int32(len(ep.cent)),
        cp.sum(u, axis=1), cp.sum(q**2, axis=1), np.int32(SHORT), np.int32(HOT), estimates))
    selected = cp.argsort(estimates, axis=1)[:, :FINAL]
    return cp.take_along_axis(ids, selected, axis=1)


class Pipeline:
    def __init__(self, ep, native):
        self.ep = ep
        self.queues = [PageQueue(BATCH*SHORT, 8, HOT, RAW_PAGES),
                       PageQueue(BATCH*FINAL, 4, 0, 0)]
        self.hosts = [HostPublisher(BATCH*SHORT, 8, HOT, RAW_PAGES, native),
                      HostPublisher(BATCH*FINAL, 4, 0, 0, native)]
        self.fixtures = [Fixture(ep.ext, 8, HOT, RAW_PAGES), Fixture(ep.raw, 4, 0, 0)]
        # Distinct slices of the existing allocation permit post-run audits of both responses.
        backing = ep.stage.view("u1").reshape(-1, 4096)
        self.stages = [backing[:BATCH*SHORT], backing[BATCH*SHORT:BATCH*(SHORT+FINAL)]]
        self.events = [cp.cuda.Event() for _ in range(7)]

    def execute(self, short, policy, epoch):
        def plan(j, ids):
            if policy in ("host","native_host"):
                self.hosts[j].submit(self.queues[j], ids, epoch, native=(policy=="native_host"))
            else:
                self.queues[j].submit(ids, epoch)

        span = policy == "device_span"
        for stage in self.stages:
            stage.fill(0xAD)
        ev = self.events
        cp.cuda.Stream.null.synchronize()
        start = perf_counter_ns()
        ev[0].record()
        plan(0, short)
        ev[1].record()
        self.fixtures[0].fetch(self.queues[0], self.stages[0], epoch, span)
        ev[2].record()
        ids = decode(self.ep, short, self.queues[0].slot, self.stages[0])
        ev[3].record()
        plan(1, ids)
        ev[4].record()
        self.fixtures[1].fetch(self.queues[1], self.stages[1], epoch, span)
        ev[5].record()
        dist = cp.empty((BATCH, FINAL), dtype="f4")
        self.ep.l2((FINAL,BATCH), (32,), (self.stages[1], self.queues[1].slot,
                                          self.ep.gq, dist, np.int32(FINAL)))
        order = cp.argsort(dist, axis=1)[:, :TOP]
        top = cp.take_along_axis(ids, order, axis=1)
        ev[6].record()
        answers = top.get()
        wall = (perf_counter_ns() - start)/1000.
        parts = [1000*cp.cuda.get_elapsed_time(a, b) for a, b in zip(ev[:-1], ev[1:])]
        times = dict(zip(("plan_code_us","proxy_code_us","refine_us",
                          "plan_raw_us","proxy_raw_us","rank_us"), parts))
        times.update(post_scan_wall_us=wall,wall_tail_us=wall-sum(parts))
        return answers, ids.get(), dist.get(), times


def hits(answers, truth):
    return int((answers[:, :, None] == truth[:, None, :]).any(2).sum())


def collect(pipe, start, policies, epoch):
    ep = pipe.ep
    cp.cuda.Stream.null.synchronize()
    tick = perf_counter_ns()
    short, _ = Bench.search(ep, start, BATCH, 350, SHORT)
    cp.cuda.runtime.deviceSynchronize()
    scan = (perf_counter_ns() - tick)/1000.
    short_cpu = short.get()
    if short_cpu.min() < 0 or short_cpu.max() >= ROWS:
        raise ValueError("out-of-range live native short ID")
    for f in pipe.fixtures:
        f.load(short_cpu)
    cp.cuda.Stream.null.synchronize()
    measured = {}
    for name in policies:
        tag = (epoch-1)*len(POLICIES) + POLICIES.index(name) + 1
        answers, ids, dist, times = pipe.execute(short, name, tag)
        desc = [fix.audit(q,stage,rows,tag,name=="device_span") for fix,q,stage,rows in
                zip(pipe.fixtures,pipe.queues,pipe.stages,(short_cpu,ids))]
        # Independent original FP16 vectors, keyed by external ID, reconstruct CPU L2.
        fix = pipe.fixtures[1]
        ix = np.searchsorted(fix.keys, ids//4)
        raw = fix.data.view("<f2").reshape(-1,4,512)[ix,ids%4].astype("f4")
        cpu_dist = np.square(raw - ep.q[start:start+BATCH,None,:]).sum(2)
        np.testing.assert_allclose(dist, cpu_dist, rtol=2e-6, atol=1e-6)
        np.testing.assert_array_equal(answers,
            np.take_along_axis(ids,np.argsort(dist,axis=1,kind="stable")[:,:TOP],axis=1))
        # Count exact CPU ranking agreement separately. Near-ties between FP32
        # accumulation orders may exchange IDs; their CPU scores must be within tolerance.
        cpu_order = np.argsort(cpu_dist,axis=1,kind="stable")[:,:TOP]
        cpu_top = np.take_along_axis(ids,cpu_order,axis=1)
        matches = answers[:,:,None] == ids[:,None,:]
        if not matches.any(axis=2).all():
            raise ValueError("top-10 references a noncandidate")
        returned = np.take_along_axis(cpu_dist,matches.argmax(2),axis=1)
        expected = np.take_along_axis(cpu_dist,cpu_order,axis=1)
        np.testing.assert_allclose(returned,expected,rtol=2e-6,atol=1e-6)
        times["cpu_top10_exact_rows"] = int(np.all(cpu_top==answers,axis=1).sum())
        times["scan_us"] = scan
        times["sw_us"] = scan + times["post_scan_wall_us"]-times["proxy_code_us"]-times["proxy_raw_us"]
        times["correct_hits"] = hits(answers, ep.truth[start:start+BATCH,:TOP])
        for (d,transferred),kind,unit in zip(desc,("code","raw"),(512,1024)):
            times[kind+"_useful_bytes"] = unit*sum(int(m).bit_count() for m in d[:,2])
            times[kind+"_transferred_bytes"] = transferred
        measured[name] = (times, [d[:,[0,2]].copy() for d,_ in desc], ids, dist, answers, cpu_top)
    for name in policies:
        for j in (2,3,4,5):
            np.testing.assert_array_equal(measured["host"][j],measured[name][j])
        for i in range(2):
            np.testing.assert_array_equal(measured["host"][1][i],measured[name][1][i])
    ep.memory()
    return short_cpu, measured


def compile_native(out):
    source = Path(__file__).with_name("live_host.cpp")
    target = out/"live_host.so"
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",str(source),"-o",str(target)],
                   check=True)
    native = ctypes.CDLL(str(target.resolve())).plan_host
    native.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*6 + [ctypes.c_void_p]*3
    native.restype = ctypes.c_int
    return native


def benchmark(a):
    native = compile_native(a.out)
    ep = Spill(30)
    for source in (ep.ext,ep.raw):
        source._mmap.madvise(mmap.MADV_RANDOM)
    pipe = Pipeline(ep, native)
    if a.fixture_aio:
        from live_fixture_aio import FixtureAIO

        if ep.reader._handle == ep.disk._handle:
            raise RuntimeError("the raw and code AIO contexts must be independent")
        for fixture, library in zip(pipe.fixtures, (ep.reader, ep.disk)):
            fixture.aio = FixtureAIO(fixture.source, BATCH*SHORT, library)
    print(f"fixture ready; starting preheat, device_used={ep.peak/(1<<30):.3f} GiB",flush=True)
    for b in range(a.warmup):
        collect(pipe, b*BATCH, POLICIES, b+1)
    archived = np.load(ARCHIVE)
    old_ids, old_top = archived["candidates"][:1024],archived["answers"][:1024]
    archived.close()
    short_ids,final_ids,scores,answers,cpu_answers = [],[],[],[],[]
    page_sets = {"code":[], "raw":[]}
    masks = {"code":[], "raw":[]}
    offsets = {"code":[0], "raw":[0]}
    trace_index = archive_top_changes = archive_id_changes = 0
    with (a.out/"batches.csv").open("x") as log:
        for rep in range(a.passes):
            for b in range(a.n//BATCH):
                epoch = 1+a.warmup+rep*(a.n//BATCH)+b
                i = b*BATCH
                shift = (b+rep) % len(POLICIES)
                order = POLICIES if rep%2==0 else POLICIES[::-1]
                policies = order[shift:]+order[:shift]
                short, both = collect(pipe,256+i,policies,epoch)
                _,_,ids,dist,top,cpu_top=both["device"]
                archive_id_changes += int(np.any(ids!=old_ids[i:i+BATCH],axis=1).sum())
                archive_top_changes += int(np.any(top!=old_top[i:i+BATCH],axis=1).sum())
                short_ids.append(short)
                final_ids.append(ids)
                scores.append(dist)
                answers.append(top)
                cpu_answers.append(cpu_top)
                for name in policies:
                    t, pages, arm_ids, arm_dist, arm_top, _ = both[name]
                    record = {"pass":rep,"batch":b,"policy":name,"trace_index":trace_index,
                              "query_start":256+i,"nq":BATCH,"short_hash":digest(short),
                              "candidates_hash":digest(arm_ids),"top10_hash":digest(arm_top),
                              "scores_hash":digest(arm_dist),"peak_bytes":ep.peak,**t}
                    if not trace_index:
                        writer=csv.DictWriter(log,record.keys())
                        writer.writeheader()
                    writer.writerow(record)
                    trace_index+=1
                    for kind,seq in zip(("code","raw"),pages):
                        page_sets[kind].append(seq[:,0])
                        masks[kind].append(seq[:,1].astype("u1"))
                        offsets[kind].append(offsets[kind][-1]+len(seq))
            log.flush()
            print(f"pass {rep+1} complete; {a.n} queries",flush=True)
    trace = {}
    for kind in page_sets:
        trace[kind+"_pages"] = np.concatenate(page_sets[kind]).astype("i4")
        trace[kind+"_masks"] = np.concatenate(masks[kind])
        trace[kind+"_offsets"] = np.array(offsets[kind],dtype="i8")
    np.savez_compressed(a.out/"pages.npz",**trace)
    out = {k:np.concatenate(a).astype(dtype) for k,a,dtype in (
        ("short_ids",short_ids,"i8"),("final_ids",final_ids,"i8"),
        ("scores",scores,"f4"),("top10",answers,"i8"),("cpu_top10",cpu_answers,"i8"))}
    out["truth"] = ep.truth[256:256+a.n,:TOP]
    np.savez_compressed(a.out/"outputs.npz",**out)
    summary = dict(passes=a.passes,queries_per_pass=a.n,warmup_batches=a.warmup,
                   dataset="LAION 30M 512D FP16",probe=350,short=SHORT,final=FINAL,
                   fixture_reader="direct-aio" if a.fixture_aio else "mmap",
                   shared_scan=True,peak_bytes=ep.peak,device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                   cupy=cp.__version__,numpy=np.__version__,
                   query_hash=digest(ep.q[256:256+a.n]),
                   historical_top10_order_changed_queries=archive_top_changes,
                   historical_candidate_order_changed_queries=archive_id_changes)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
    ep.lib.ivf_close(ep.handle)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--n",type=int,default=1024)
    parser.add_argument("--passes",type=int,default=2)
    parser.add_argument("--warmup",type=int,default=4)
    parser.add_argument("--fixture-aio",action="store_true",
                        help="prepare backing from the same source files using native 32-deep direct reads")
    args=parser.parse_args()
    if not (BATCH<=args.n<=1024 and args.n%BATCH==0 and args.passes>0 and 1<=args.warmup<=64):
        parser.error("use a multiple of 4 up to 1024, at least one pass and 1..64 warmup batches")
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ("batches.csv","pages.npz","outputs.npz","summary.json","live_host.so"):
        if (args.out/name).exists():
            raise FileExistsError(args.out/name)
    benchmark(args)
