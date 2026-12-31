"""Overlap a query's direct page reads + CPU scoring with later GPU retrieval."""
import ctypes as ct
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).with_name("strongnvme")))
from benchmark import factory
from reader import DirectReader, P, TRACE, DISK, check, process_reads
from service import OUT as STRICT
from run import recall

OUT=Path("build/strongpipe")
OUT.mkdir(exist_ok=True)
CLOCK=time.perf_counter_ns

class Slot:
    def __init__(self,n,depth):
        self.disk=DirectReader(DISK/f"{n}m.f16",depth)
        self.buf=np.empty(257*4096,dtype="u1")
        self.aligned=self.buf.ctypes.data+(-self.buf.ctypes.data)%4096
        self.scores=np.empty(256,"f4")
        self.result=np.empty(10,"i8")
        self.lib=ct.CDLL("build/strongdram/host.so")
        self.lib.cpu_rerank.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
        self.lib.cpu_rerank.restype=None

    def finish(self,ids,query):
        pages,inverse=np.unique(ids//4,return_inverse=True)
        pages=pages.astype("i4")
        check(self.disk.disk_read(pages.ctypes.data,len(pages),self.aligned))
        slots=(inverse*4+ids%4).astype("i8")
        self.lib.cpu_rerank(self.aligned,slots.ctypes.data,query.ctypes.data,self.scores.ctypes.data,
                            self.result.ctypes.data,1,1)
        answer=4*pages[self.result//4].astype("i8")+self.result%4
        return CLOCK(),answer,len(pages)*4096

class MissedMean(Exception):
    """Lower bound on eventual mean over all scheduled post-warmup requests."""


def execute(ep,pool,slots,rows,stamps=None,certify_after=None):
    free=list(range(len(slots)))
    pending={}
    output=[None]*len(rows)
    start=CLOCK()
    def drain():
        finished,_=wait(pending,return_when=FIRST_COMPLETED)
        for job in finished:
            slot,index,code_bytes=pending.pop(job)
            done,answer,raw_bytes=job.result()
            output[index]=((done-start)/1e6,answer,raw_bytes+code_bytes)
            free.append(slot)
    for i,row in enumerate(rows):
        if not free:drain()
        if certify_after is not None:
            # Even instantaneous service of all unissued queries cannot erase
            # lateness their scheduled arrivals have already accumulated.
            now=(CLOCK()-start)/1e6
            unissued=stamps[max(i,certify_after):]
            lower=np.maximum(0,now-unissued).sum()/(len(stamps)-certify_after)
            if lower>10:
                while pending:drain()
                raise MissedMean(float(lower))
        if stamps is not None:
            left=stamps[i]-(CLOCK()-start)/1e6
            if left>.12:time.sleep((left-.06)/1000)
            while (CLOCK()-start)/1e6<stamps[i]: pass
        labels,_=ep.search(int(row),1,P[ep.count],256)
        ids=labels.get()[0]
        idx=free.pop()
        future=pool.submit(slots[idx].finish,ids,ep.q[row])
        pending[future]=(idx,i,getattr(ep,"code_pages",0)*4096)
    while pending:drain()
    return output

def run(n, supplemental=False):
    ep=factory(n);ep.mode="nvme"
    config=json.loads((Path("build/strongnvme")/f"{n}m.tune.json").read_text())
    slots=[Slot(n,config["selected"]["raw"]) for _ in range(8)]
    expected=np.load(STRICT/f"{n}m.strict.answers.npy")
    acc=recall(expected,ep.truth[256:])
    pool=ThreadPoolExecutor(max_workers=8)
    samples=execute(ep,pool,slots[:4],range(256,1280))
    assert np.array_equal(np.sort(np.stack([s[1] for s in samples])),np.sort(expected))
    byte_count=np.array([s[2] for s in samples])
    candidates=[]
    for w in (2,4,8):
        timed=execute(ep,pool,slots[:w],np.arange(256))
        ends=np.array([s[0] for s in timed])
        capacity=224*1000/(max(ends)-max(ends[:32]))
        candidates.append((capacity,w))
    screen=[];checks=[]
    def live(w,rate,seed,seconds,matched=False):
        rng=np.random.default_rng(seed)
        count=max(128,round(rate*seconds))
        stamps=rng.exponential(1000/rate,count).cumsum()
        rows=rng.integers(0,1024,count)
        trim=count//5
        if matched:
            stamps*=byte_count[rows[trim:]].sum()*1000/80e6/(stamps[-1]-stamps[trim-1])
        t0=process_reads()
        data=execute(ep,pool,slots[:w],rows+256,stamps)
        io=process_reads()-t0
        ends=np.array([s[0] for s in data])
        assert np.array_equal(np.sort(np.stack([s[1] for s in data])),np.sort(expected[rows]))
        sizes=np.array([s[2] for s in data])
        assert np.array_equal(sizes,byte_count[rows]) and io>=sizes.sum()
        delta=ends[trim:]-stamps[trim:]
        elapsed=max(ends)-stamps[trim-1]
        qps=delta.size*1000/elapsed
        arrivals=delta.size*1000/(stamps[-1]-stamps[trim-1])
        late=float(np.mean(delta[len(delta)//2:]))
        return dict(lat_ms=float(delta.mean()),late_mean_ms=late,completed_qps=qps,
                    realized_offered_qps=arrivals,tier_MBps=sizes[trim:].sum()/elapsed/1000,
                    passed=bool(max(delta.mean(),late)<=10 and qps>=.975*arrivals))
    def test(w,rate,seeds,seconds,output):
        pair=[live(w,rate,seed,seconds) for seed in seeds]
        row=dict(b=1,workers=w,rate=rate,trials=pair,passed=all(t["passed"] for t in pair))
        output.append(row)
        print(n,w,round(rate),[round(t["lat_ms"],2) for t in pair],row["passed"],flush=True)
        return row["passed"]
    if supplemental:
        # A low offered rate can let CPU, GPU and NVMe clocks drop. Search the
        # high-rate band independently of whether each lower load passed.
        assert n == 30
        result_file = OUT / "30m.load.json"
        original = json.loads(result_file.read_text())
        grid = {1:[75.,90.,100.]}
        for rate in grid[1]:
            test(1,rate,(7017,25017),1.5,screen)
        for cap, workers in sorted(candidates, reverse=True):
            rates = {60., 75., 90., 105., 110., round(.85*cap,1),
                     round(.92*cap,1), round(.98*cap,1)}
            grid[workers] = sorted(rates)
            # Randomize rate order within each window to limit drift bias.
            order = np.random.default_rng(55211+workers).permutation(list(sorted(rates)))
            for rate in order:
                test(workers, float(rate), (7017,25017), 1.5, screen)
        passing = sorted((r for r in screen if r["passed"]), key=lambda r:-r["rate"])
        # Two near-target screen points can still reach the threshold over a
        # longer trace. Try both to reduce false negatives from short windows.
        def miss(r):
            return max(max(t["lat_ms"], t["late_mean_ms"]) for t in r["trials"])
        nearby = sorted((r for r in screen if not r["passed"]), key=miss)
        options = passing[:4] + nearby[:2]
        confirmed = []
        for r in options:
            if test(r["workers"],r["rate"],(12933,84519),8,checks):
                confirmed.append(checks[-1])
        def completed(r):
            return np.mean([t["completed_qps"] for t in r["trials"]])
        extra_best = max(confirmed,key=completed) if confirmed else None
        primary = original["best"]
        matched = None
        if extra_best and (not primary or completed(extra_best)>completed(primary)):
            w = extra_best["workers"]
            matched = [live(w,80e6/byte_count.mean(),seed,8,True) for seed in (12933,84519)]
            original["previous_best"] = primary
            original["previous_matched80"] = original["matched80"]
            original["best"] = extra_best
            original["matched80"] = {"workers":w, "trials":matched}
        ep.memory()
        extra = dict(n=n,grid=grid,capacity_estimates=candidates,screen=screen,confirmation=checks,
                     best=extra_best,peak=ep.peak/2**30,matched80=matched)
        (OUT/"30m.extra.json").write_text(json.dumps(extra,indent=2))
        original["supplement_file"] = "30m.extra.json"
        original["peak"] = max(original["peak"],extra["peak"])
        tmp = result_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(original,indent=2))
        tmp.replace(result_file)
        pool.shutdown()
        for slot in slots:slot.disk.close()
        return
    # Screen each concurrency around its initial operating estimate.
    for cap,w in sorted(candidates,reverse=True):
        lo,hi=0.,cap*1.04
        for _ in range(4):
            rate=(lo+hi)/2 if lo or hi<cap else cap*.76
            rate=round(rate,1)
            if test(w,rate,(7017,25017),1.4,screen):lo=rate
            else:hi=rate
    best=None
    rates={}
    for r in screen:
        if r["passed"]:rates[r["workers"]]=max(rates.get(r["workers"],0),r["rate"])
    if not rates:rates[2]=30.
    for _ in range(7):
        w=max(rates,key=rates.get);rate=rates.pop(w)
        if test(w,rate,(12933,84519),8,checks):
            best=checks[-1];break
        if rate>35:rates[w]=round(rate*.9,1)
        if not rates:break
    w=best["workers"] if best else 2
    matched=[live(w,80e6/byte_count.mean(),seed,8,True) for seed in (12933,84519)]
    ep.memory()
    (OUT/f"{n}m.load.json").write_text(json.dumps(dict(n=n,recall=acc,peak=ep.peak/2**30,
            best=best,screen=screen,confirmation=checks,matched80={"trials":matched}),indent=2))
    pool.shutdown()
    for slot in slots:slot.disk.close()
if __name__=="__main__":run(int(sys.argv[1]),"--supplemental" in sys.argv[2:])
