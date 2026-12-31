"""Run a strict IVF Top-256 rerank with a resident host array and tuned computation."""
import argparse
import ctypes as ct
import json
import mmap
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np
from bench import Bench, WORK
from load import forecast, trial
from live_bandwidth import matched_trials
from qualify import qualifies
from run import recall
from service import BATCH, DISK, OUT as REFERENCE, freeze

OUT = Path("build/strongdram")
METHODS = ("cpu", "gather", "mapped")


class Strong(Bench):
    def __init__(self, size):
        super().__init__(size, disk_path=DISK / f"{size}m.f16")
        space = mmap.mmap(-1, self.raw.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.corpus = np.ndarray((size * 1_000_000, 512), "f2", buffer=space)
        self.corpus[:] = self.raw.reshape(self.corpus.shape)
        self.scores = np.empty((128, 256), "f4")
        self.answer = np.empty((128, 10), "i8")
        self.hostcode = ct.CDLL(str(OUT / "host.so"))
        self.hostcode.gather_vectors.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
        self.hostcode.cpu_rerank.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 2
        self.hostcode.gather_vectors.restype = self.hostcode.cpu_rerank.restype = None
        self.p = 20 if size == 1 else 200
        self.workers = 1
        self.method = "cpu"
        self.offsets = cp.arange(128 * 256, dtype="i4")
        self.device_scores = cp.empty((128, 256), dtype="f4")
        self.mapped = None
        freeze(self, 1, self.p)

    def map_corpus(self):
        cp.cuda.runtime.hostRegister(self.corpus.ctypes.data, self.corpus.nbytes, 2)
        ptr = ct.c_uint64()
        driver = ct.CDLL("libcuda.so.1")
        status = driver.cuMemHostGetDevicePointer_v2(
            ct.byref(ptr), ct.c_void_p(self.corpus.ctypes.data), ct.c_uint(0))
        if status:
            cp.cuda.runtime.hostUnregister(self.corpus.ctypes.data)
            raise RuntimeError(f"cuMemHostGetDevicePointer_v2 returned {status}")
        mem = cp.cuda.UnownedMemory(ptr.value, self.corpus.nbytes, self.corpus)
        self.mapped = cp.ndarray(self.corpus.shape, "f2", memptr=cp.cuda.MemoryPointer(mem, 0))

    def request(self, i, b, mode):
        start = perf_counter_ns()
        device, _ = self.search(i, b, self.p, 256)
        if self.method == "mapped":
            slots = device.astype("i4")
            payload = self.mapped
        else:
            ids = device.get()
            if self.method == "cpu":
                answer = self.answer[:b]
                self.hostcode.cpu_rerank(self.corpus.ctypes.data, ids.ctypes.data,
                    self.q[i:i+b].ctypes.data, self.scores.ctypes.data, answer.ctypes.data,
                    b, self.workers)
                return (perf_counter_ns()-start)/1e6, answer, 0, 0
            host = self.host.reshape(-1, 512)[:b*256]
            self.hostcode.gather_vectors(self.corpus.ctypes.data, ids.ctypes.data,
                                         host.ctypes.data, b*256, self.workers)
            payload = self.stage.reshape(-1, 512)[:b*256]
            payload.set(host)
            slots = self.offsets[:b*256]
        exact = self.device_scores[:b]
        self.l2((256,b),(32,),(payload,slots,self.gq,exact,np.int32(256)))
        answer = cp.take_along_axis(device, cp.argsort(exact, axis=1)[:,:10], axis=1).get()
        return (perf_counter_ns()-start)/1e6, answer, 0, 0


def path(ep, method, batch):
    return OUT / f"{ep.count}m.{method}.{batch}.json"


def measure(ep):
    for method in METHODS:
        ep.method = method
        if method == "mapped":
            try: ep.map_corpus()
            except (RuntimeError, cp.cuda.runtime.CUDARuntimeError) as exc:
                print("mapped unavailable", repr(exc), flush=True)
                continue
        for b in BATCH:
            warm = np.arange(0, 256, b)
            ep.request(0, b, "dram")
            if method != "mapped":
                runs = {}
                for workers in (1, 4, 8):
                    ep.workers = workers
                    calls = np.resize(warm, max(8, min(len(warm),32)))
                    runs[workers] = np.median([ep.request(int(i), b, "dram")[0] for i in calls])
                ep.workers = min(runs, key=runs.get)
            times, out = [], []
            for i in range(256,1280,b):
                ms, ans, _, _ = ep.request(i, b, "dram")
                times.append(ms)
                out.append(ans.copy())
            answers = np.concatenate(out)
            baseline = np.load(REFERENCE / f"{ep.count}m.strict.answers.npy")
            if not np.array_equal(np.sort(answers,axis=1), np.sort(baseline,axis=1)):
                raise AssertionError(f"{ep.count}M {method} b={b}: Top-10 mismatch")
            ep.memory()
            sample = {"n":ep.count,"mode":method,"b":b,"p":ep.p,"times":times,
                      "workers":ep.workers if method!="mapped" else 0,
                      "recall":recall(answers, ep.truth[256:]),"peak":ep.peak/2**30}
            path(ep,method,b).write_text(json.dumps(sample))
            print(ep.count, method,b, sample["workers"], round(np.mean(times),3), flush=True)


def run_load(ep):
    options = []
    for method in METHODS:
        for b in BATCH:
            f = path(ep,method,b)
            if not f.exists():continue
            s = json.loads(f.read_text())
            rate = forecast(s["times"],b)
            if rate: options.append((rate,method,b,s["workers"]))
    options.sort(reverse=True)
    # Give every implementation an independently timed screening opportunity.
    shortlist = list(dict.fromkeys([next(o for o in options if o[1]==m)
                                   for m in METHODS if any(o[1]==m for o in options)] + options[:2]))
    attempts = []
    for initial,method,b,workers in shortlist:
        ep.method,ep.workers = method,workers
        if method=="mapped" and ep.mapped is None:ep.map_corpus()
        lo,hi = 0,None
        rate = .94*initial
        for _ in range(5):
            rate = round(rate,1)
            trials = [trial(ep,"dram",b,rate,seed,1.6) for seed in (7017,25017)]
            passed = all(qualifies(t,rate) for t in trials)
            entry = dict(method=method,b=b,workers=workers,rate=rate,passed=passed,trials=trials)
            attempts.append(entry)
            if passed:
                lo=rate; rate=(lo+hi)/2 if hi else rate*1.10
            else:
                hi=rate; rate=(lo+hi)/2 if lo else rate*.80
            if lo and hi and hi/lo<1.06:break
        print("screened",ep.count,method,b,lo,flush=True)
    passed = [x for x in attempts if x["passed"]]
    if not passed:raise RuntimeError("No screening point passed.")
    confirmed = []
    while passed:
        candidate = max(passed,key=lambda r:r["rate"])
        passed.remove(candidate)
        ep.method,ep.workers = candidate["method"],candidate["workers"]
        rate = candidate["rate"]
        trials = [trial(ep,"dram",candidate["b"],rate,seed,8.) for seed in (12933,84519)]
        known = {**candidate,"trials":trials,"passed":all(qualifies(t,rate) for t in trials)}
        confirmed.append(known)
        if known["passed"]:break
        passed.append({**candidate,"rate":round(.92*rate,1)})
        if len(confirmed)>15:raise RuntimeError("Cannot confirm load")
    best=confirmed[-1]
    ep.method=best["method"]
    ep.workers=json.loads(path(ep,ep.method,1).read_text())["workers"]
    target=80e6/(256*1024)
    low=matched_trials(ep, "dram", np.full(1024,256*1024))
    ep.memory()
    out=dict(best=best,contenders=attempts,confirmation=confirmed,matched80=dict(target_qps=target,
             trials=low,achieved_MBps=np.mean([r["path_gbs"] for r in low])*1000),
             peak=ep.peak/2**30)
    (OUT/f"{ep.count}m.summary.json").write_text(json.dumps(out,indent=2))
    print("confirmed",ep.count,best["method"],best["rate"],best["b"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("size",type=int,choices=[1,10])
    parser.add_argument("action",choices=["service","load"])
    args=parser.parse_args()
    ep=Strong(args.size)
    try:
        (measure if args.action=="service" else run_load)(ep)
    finally:
        if ep.mapped is not None:cp.cuda.runtime.hostUnregister(ep.corpus.ctypes.data)
