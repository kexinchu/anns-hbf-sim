"""Time and validate exact GPU read plans; export dependency-preserving HBF streams."""
import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

import layouts
import bench

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hbf-replay"))
import capture

PTR = ct.c_void_p
INT = ct.c_int
GROUPS = ("atomic", "warp", "sort", "blocksort")


class ReadPlan(ct.Structure):
    _fields_ = [(name, PTR) for name in
                "image queries desc head next live counts pin_slot pinned dist fills pages times ends".split()
                ] + [(name, INT) for name in ("np", "width", "slots")]


def load_library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.opt_stamp.argtypes = [PTR, PTR]
    lib.opt_plan.argtypes = [PTR] + [INT]*3 + [PTR]*6
    lib.opt_finish.argtypes = [PTR, INT, ct.c_bool, INT, INT] + [PTR]*6
    lib.opt_read.argtypes = [PTR, ReadPlan, ct.c_bool, ct.c_bool, INT, PTR, INT, INT, PTR]
    return lib


def checked(status):
    if status:
        raise RuntimeError(f"CUDA launch failed with status {status}")


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def measure(graphs, reps, scrub, sink):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in graphs}
    for rep in range(reps):
        names = list(graphs)
        shift = rep % len(names)
        for name in names[shift:] + names[:shift]:
            torch.sum(scrub, dim=0, out=sink)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(round(start.elapsed_time(end)*1e9))  # ms -> ps
    return samples


def emit(path, npages, seqs, ticks, duration, samples, gate_key):
    total = int(np.median(samples["full"]))
    gate = int(np.median(samples[gate_key])) if gate_key else 0
    if not 0 <= gate < total or duration <= 0:
        raise ValueError("invalid measured GPU timing")
    scaled = [np.rint(t * (total-gate)/duration).astype(np.int64) for t in ticks]
    tail = total-gate-max(t[-1] for t in scaled)
    if tail < 0:
        raise ValueError("negative top-k tail")
    rows = [f"{npages} {len(seqs)} {gate} {tail} {total}"]
    for seq, times in zip(seqs, scaled, strict=True):
        if len(times) != len(seq)+1 or times[0] < 0 or np.any(np.diff(times) < 0):
            raise ValueError("invalid per-worker GPU clock")
        pairs = " ".join(f"{p} {gap}" for p,gap in zip(seq, np.diff(times), strict=True))
        rows.append(f"{len(seq)} {times[0]} {pairs}".rstrip())
    path.write_bytes(gzip.compress(("\n".join(rows)+"\n").encode(), mtime=0))
    return {"fills":sum(map(len, seqs)), "max_worker_fills":max(map(len,seqs)),
            "image_pages":npages, "gate_ps":gate, "gpu_only_ps":total, "samples_ps":samples}


def make_image(mapping, records, kinds):
    if not np.array_equal(kinds, mapping >> layouts.SHIFT):
        raise ValueError("layout and codec disagree")
    addresses = mapping & ((1 << layouts.SHIFT)-1)
    order = np.argsort(addresses)
    sizes = np.array([len(r) for r in records])
    ends = addresses + sizes
    if (np.any(ends[order[:-1]] > addresses[order[1:]]) or
            np.any((ends-1)//4096 != addresses//4096) or np.any(addresses % 4)):
        raise ValueError("overlapping or unaligned records")
    image = np.zeros(((max(ends)+4095)//4096)*4096, np.uint8)
    for pos, end, record in zip(addresses, ends, records, strict=True):
        image[pos:end] = np.frombuffer(record,np.uint8)
    return torch.from_numpy(image.reshape(-1,4096)).cuda()


class Trial:
    def __init__(self, lib, image, mapping, train, group, compact, pins):
        self.lib, self.group, self.compact = lib, GROUPS.index(group), compact
        self.workers = 64-pins
        self.npages = len(image)
        self.map = torch.from_numpy(mapping).cuda()
        self.physical_pages = layouts.page_ids(mapping)
        def alloc(shape, dtype=torch.int32):
            return torch.empty(shape, device="cuda", dtype=dtype)
        self.ids, self.queries = alloc(2048), alloc((32,128), torch.float32)
        self.keys, self.sorted = alloc(2048), alloc(2048)
        self.order = alloc(2048, torch.int64)
        self.desc, self.head, self.next = alloc(2048), alloc(len(image)), alloc(2048)
        self.live, self.counts = alloc(len(image)), alloc((len(image)+255)//256)
        self.dist, self.top = alloc(2048,torch.float32), alloc((32,10))
        self.fills = alloc(self.workers)
        self.pages = alloc((self.workers,2048))
        self.times = alloc(self.pages.shape,torch.int64)
        self.ends, self.markers = alloc(self.workers,torch.int64), alloc(2,torch.int64)
        self.resident = np.zeros(len(image),bool)
        if pins:
            freq = np.bincount(self.physical_pages[train].ravel(),minlength=len(image))
            hot = np.argsort(-freq,kind="stable")[:pins]
            slot = np.full(len(image),-1,np.int32)
            slot[hot] = np.arange(pins)
            self.resident[hot] = True
            self.pin_slot = torch.from_numpy(slot).cuda()
            self.pinned = image[torch.from_numpy(hot).cuda()].contiguous()
        self.plan = ReadPlan(image.data_ptr(), self.queries.data_ptr(), self.desc.data_ptr(),
            self.head.data_ptr(), self.next.data_ptr(), self.live.data_ptr(), self.counts.data_ptr(),
            self.pin_slot.data_ptr() if pins else None, self.pinned.data_ptr() if pins else None,
            self.dist.data_ptr(), self.fills.data_ptr(), self.pages.data_ptr(), self.times.data_ptr(),
            self.ends.data_ptr(), len(image), 64, 2048)
        self.graphs = None

    def prep(self):
        stream = torch.cuda.current_stream().cuda_stream
        checked(self.lib.opt_plan(stream, self.group, 2048, self.npages, self.ids.data_ptr(),
                self.map.data_ptr(), self.desc.data_ptr(), self.keys.data_ptr(), self.head.data_ptr(),
                self.next.data_ptr()))
        if self.group == GROUPS.index("sort"):
            torch.sort(self.keys, stable=True, out=(self.sorted, self.order))
        checked(self.lib.opt_finish(stream, self.group, self.compact, 2048, self.npages,
                self.sorted.data_ptr(), self.order.data_ptr(), self.head.data_ptr(),
                self.next.data_ptr(), self.live.data_ptr(), self.counts.data_ptr()))

    def read(self, record):
        checked(self.lib.opt_read(torch.cuda.current_stream().cuda_stream, self.plan, self.compact,
                record, self.workers, self.ids.data_ptr(), 32, 10, self.top.data_ptr()))

    def full(self):
        self.prep()
        self.read(False)

    def profile(self):
        self.prep()
        stream = torch.cuda.current_stream().cuda_stream
        checked(self.lib.opt_stamp(stream, self.markers.data_ptr()))
        self.read(True)
        checked(self.lib.opt_stamp(stream, self.markers[1:].data_ptr()))

    def batch(self, base, q, ids, reps, scrub, sink, path):
        self.ids.copy_(torch.from_numpy(ids.ravel()))
        self.queries.copy_(torch.from_numpy(q.astype(np.float32)))
        if self.graphs is None:
            self.graphs = {"full":graph(self.full), "plan":graph(self.prep)}
            self.profile_graph = graph(self.profile)
        delta = base[ids].astype(np.int32)-q[:,None,:]
        oracle = np.square(delta).sum(axis=2,dtype=np.int64)
        top = np.take_along_axis(ids,np.lexsort((ids,oracle),axis=1)[:,:10],axis=1)
        pages = np.unique(self.physical_pages[ids])
        owner = (np.arange(len(pages)) if self.compact else pages) % self.workers
        streams = [pages[(owner==s) & ~self.resident[pages]] for s in range(self.workers)]
        def verify():
            np.testing.assert_array_equal(self.dist.cpu().numpy().reshape(32,64), oracle)
            np.testing.assert_array_equal(self.top.cpu().numpy(), top)
            np.testing.assert_array_equal(self.fills.cpu().numpy(), list(map(len,streams)))
        self.dist.fill_(-1)
        self.top.fill_(-1)
        self.graphs["full"].replay()
        verify()
        samples = measure(self.graphs,reps,scrub,sink)
        stamps, durations = [[] for _ in streams], []
        for _ in range(5):
            torch.sum(scrub, dim=0, out=sink)
            self.profile_graph.replay()
            verify()
            start,end = self.markers.cpu().tolist()
            durations.append(end-start)
            obs, times, ends = self.pages.cpu().numpy(),self.times.cpu().numpy(),self.ends.cpu().numpy()
            for s,seq in enumerate(streams):
                np.testing.assert_array_equal(obs[s,:len(seq)],seq)
                ticks = np.r_[times[s,:len(seq)],ends[s]]-start
                if ticks[0]<0 or ticks[-1]>end-start or np.any(np.diff(ticks)<0):
                    raise ValueError("noncausal GPU timestamps")
                stamps[s].append(ticks)
        return emit(path,self.npages,streams,[np.median(v,axis=0) for v in stamps],
                    np.median(durations),samples,"plan")


def baseline(lib_path, ds, batches, reps, scrub, sink, out):
    lib = ct.CDLL(str(lib_path.resolve()))
    lib.run_pages.argtypes = [PTR]*7+[INT]*4+[ct.c_bool]+[PTR]*4
    lib.stamp.argtypes = [PTR,PTR]
    lib.profile_pages.argtypes = [PTR]*6+[INT]*4+[ct.c_bool]+[PTR]*7
    base, queries, ids = ds
    work = bench.PageBatch(lib,base,queries[:32],ids[:32],64,"device")
    graphs = {k:work.capture(k) for k in ("candidate","grouped","sort_only","presorted")}
    for b in batches:
        q, idx = queries[b*32:(b+1)*32], ids[b*32:(b+1)*32]
        work.check(base,q,idx,graphs=graphs)
        samples = measure({k:graphs[k] for k in ("candidate","grouped","sort_only")},reps,scrub,sink)
        for mode in ("candidate","grouped"):
            seqs,ticks,duration = capture.capture(work,lib,mode,idx,base,q,scrub,sink)
            row = emit(out/f"{mode}-{b}.txt.gz",8192,seqs,ticks,duration,
                       {"full":samples[mode],"sort":samples["sort_only"]},
                       "sort" if mode=="grouped" else None)
            save(out,mode,b,idx,row)


def save(out, policy, b, ids, row):
    row.update(policy=policy,batch=b,candidates_sha256=bench.digest(ids))
    (out/f"{policy}-{b}.json").write_text(json.dumps(row)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--batches",type=int,nargs="+",required=True,help="zero-based batch IDs")
    p.add_argument("--policy",nargs="*",default=[],help="layout:group:mod|compact[:pinned_pages]")
    p.add_argument("--baseline-lib",type=Path,help="capture and time both original policies")
    p.add_argument("--reps",type=int,default=11)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    archive=np.load(a.work/"inputs.npz")
    base,qs,ids=(archive[k] for k in ("base","queries","ids"))
    if not a.baseline_lib and not a.policy:
        p.error("specify at least one policy")
    if a.reps < 1 or min(a.batches)<0 or (max(a.batches)+1)*32>len(ids):
        p.error("invalid batch or repeat count")
    scrub=torch.ones(max(64<<20,2*torch.cuda.get_device_properties(0).L2_cache_size)//4,device="cuda")
    sink=torch.empty((),device="cuda")
    # Warm GPU clocks before comparing short graphs.
    for _ in range(128):
        torch.sum(scrub,dim=0,out=sink)
    if a.baseline_lib:
        baseline(a.baseline_lib,(base,qs,ids),a.batches,a.reps,scrub,sink,a.out)
    lib=load_library(a.work/"engine.so")
    prev_fmt=prev_key=None
    for policy in a.policy:
        key,group,routing,*extra=policy.split(":")
        pins=int(extra[0]) if extra else 0
        if routing not in ("mod","compact") or len(extra)>1 or not 0<=pins<64:
            p.error("invalid routing or persistent page count")
        fmt=key.split("-")[0]
        if fmt!=prev_fmt:
            records,kinds=layouts.records(base,fmt)
            prev_fmt=fmt
        if key!=prev_key:
            mapping=np.load(a.work/(key+".npy"))
            image=make_image(mapping,records,kinds)
            prev_key=key
        t=Trial(lib,image,mapping,ids[1024:2048],group,routing=="compact",pins)
        policy=policy.replace(":","_")
        for b in a.batches:
            sl=slice(b*32,(b+1)*32)
            res=t.batch(base,qs[sl],ids[sl],a.reps,scrub,sink,a.out/f"{policy}-{b}.txt.gz")
            save(a.out,policy,b,ids[sl],res)
        print("verified",policy,flush=True)


if __name__=="__main__":
    main()
