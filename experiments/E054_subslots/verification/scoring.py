"""Independent E054 scoring, Top-10 and resource checks. No GPU calls."""
from statistics import median, mean
from collections import defaultdict
import hashlib
import sys
import numpy as np
from reference import (E, ROOT, E39, C, N, SLOTS, sha, source, keys_and_pages, pinned, load, layout, read)


def measured(raw):
    rows=read(raw/"scores.csv")
    data=defaultdict(dict)
    for row in rows:
        k,r,b,j,t=(int(row[h]) for h in ("slots","rep","batch","group","trial"))
        assert t not in data[k,r,b,j] and t in range(3)
        val=float(row["cuda_ms"])
        assert val>0 and int(row["score_ns"])>0
        data[k,r,b,j][t]=val
    assert all(len(v)==3 for v in data.values())
    return {key:median(val.values()) for key,val in data.items()}


def audit(run,counts):
    rec=pinned(run)
    assert rec["environment"]["resource"]=="gpu"
    raw=run/"raw"
    fixture=load(raw/"stats.json")
    assert fixture["cuts"]==SLOTS and fixture["hits"]==[9742,9742]
    assert fixture["slot_bytes"]==4*2**30 and fixture["scratch_bytes"]==1800*2**20
    ctrl=load(source(E/"results/gpu-001/raw/checks.json"))["bytes_used"]
    # Add the separate GPU control peak and another full SQ/CQ pair plus
    # per-window metadata allowance to cover two independent B64 descriptors.
    extra=2**20*(16+16+8)
    combined=fixture["peak_bytes"]+ctrl+extra
    assert combined<7*2**30
    legacy=source(E39/"score-004/raw/source/experiments/E039_gpu-ftl-sg3/code/score.cu")
    assert legacy.read_text().count("dst=c.y%524288;")==1
    assert (raw/"profile.cu").read_text()==legacy.read_text().replace("dst=c.y%524288;","dst=i;")
    inputs=load(raw/"inputs.json")
    for f,h in inputs.items():
        assert sha(f)==h
    assert str(legacy) in inputs
    print("GPU scoreboard bytes",fixture["peak_bytes"],"control fixture bytes",ctrl,
          "with additional allowance",extra,"bytes combined GiB",combined/2**30,
          "margin MiB",(7*2**30-combined)/2**20)
    truth=np.load(ROOT/C["truth"])[256:1280]
    keys=np.load(raw/"keys.npz")
    old=np.load(source(E39/"score-004/raw/keys.npz"))
    checks={(int(v["slots"]),int(v["rep"]),int(v["batch"])):v for v in read(raw/"checks.csv")}
    assert len(keys.files)==len(checks)==len(SLOTS)*32
    plan={k:layout(counts,k) for k in SLOTS}
    times=measured(raw)
    rows=read(raw/"scores.csv")
    assert len(rows)==sum(len(v) for v in plan.values())*2*3
    for row in rows:
        k,r,b,j,w,epoch=(int(row[h]) for h in ("slots","rep","batch","group","position","epoch"))
        order=SLOTS[b%len(SLOTS):]+SLOTS[:b%len(SLOTS)]
        assert (order[::-1] if r else order)[w]==k
        g=plan[k][epoch-1]
        assert (g["batch"],g["group"],g["pages"])==(b,j,int(row["pages"]))
    for k in SLOTS:
        ratios=[]
        for r in (0,1):
            hits=0
            for b in range(16):
                key=keys[f"c{k}_keys{r*16+b:02}"]
                assert key.shape==(64,10) and key.dtype==np.uint64
                assert np.array_equal(key,old[f"keys{r*16+b:02}"])
                assert (key[:,1:]>key[:,:-1]).all()
                check=checks[k,r,b]
                assert hashlib.sha256(key).hexdigest()==check["sha"]
                seen=int((key.astype("<u4")[:,:,None]==truth[64*b:64*b+64,None,:]).any(axis=2).sum())
                assert seen==int(check["hits"])
                hits+=seen
                total=sum(times[k,r,b,p["group"]] for p in plan[k] if p["batch"]==b)
                ref=times[2,r,b,0]+times[2,r,b,1]
                ratios.append(total/ref)
            assert hits==9742
        print(f"k={k} both passes hits 9742/10240, unadjusted local free time vs k2",
              *(f"{x:.7f}" for x in [min(ratios),median(ratios),mean(ratios),max(ratios)]),
              f"single-sided mean ratio {mean(max(1,x) for x in ratios):.7f}")
    assert len(checks)*640==fixture["checked_keys"]
    print("PASS",fixture["checked_keys"],"ordered keys,",len(rows),"GPU time samples")


if __name__=="__main__":
    assert __debug__
    audit(E/"results"/(sys.argv[1] if len(sys.argv)>1 else "score-002"),keys_and_pages())
