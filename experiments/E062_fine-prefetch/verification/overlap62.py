"""T231: check small-sample local CUDA score/push contention fixture."""
from cal62 import *
from collections import defaultdict
from math import isclose

def overlap():
    raw=RES/"cal-overlap-001/raw"
    pinned(raw)
    assert digest(raw/"profile.cu")==digest(SCORE/"profile.cu")
    stats=load(raw/"stats.json")
    assert stats["cuts"]==[64] and stats["slot_bytes"]==4*2**30
    assert stats["peak_bytes"]+load(GPU/"checks.json")["bytes_used"]+40*2**20<7*2**30
    keys=np.load(raw/"keys.npz")
    true=np.load(ROOT/C["truth"])[256:1280]
    check=read(raw/"checks.csv")
    hit=0
    for b in range(2):
        key=keys[f"c64_keys{b:02}"]
        assert np.array_equal(key,np.load(source(E39/"score-004/raw/keys.npz"))[f"keys{b:02}"])
        assert hashlib.sha256(key).hexdigest()==check[b]["sha"]
        h=int((key.astype("<u4")[:,:,None]==true[64*b:64*b+64,None,:]).any(2).sum())
        assert h==int(check[b]["hits"])
        hit+=h
    assert hit==stats["hits"]==1216 and stats["checked_keys"]==1280
    log=read(raw/"scores.csv")
    assert len(log)==1760
    sizes=[0,16,32,64]
    groups=spec(64)[:88]
    assert {v["batch"] for v in groups}=={0,1} and sum(v["pages"] for v in groups)==1_430_768
    total=defaultdict(list)
    prev=0
    for k,w in enumerate(log):
        g,t=divmod(k,20)
        trial,j=divmod(t,4)
        plan=groups[g]
        d={key:(float(x) if key=="cuda_ms" else int(x)) for key,x in w.items()}
        assert (d["slots"],d["trial"],d["rep"],d["epoch"])==(64,trial,0,g+1)
        assert all(d[key]==plan[key] for key in ("batch","group","pages"))
        mb=sizes[(g+1+trial+j)%4]
        assert mb==d["write_mib"]
        assert d["base"]==plan["dest"]
        assert d["other"]==(plan["dest"]+16384)%(2**20)
        r_begin,r_end=d["base"],d["base"]+d["pages"]
        w_begin,w_end=d["other"],d["other"]+mb*256
        assert w_end<=2**20 and (w_end<=r_begin or r_end<=w_begin)
        a,z,c,e=(d[q] for q in ("score_begin","score_end","write_begin","write_end"))
        assert z>a>=prev and d["cuda_ms"]>0
        if mb: assert e>c>=prev
        else: assert c==e==0
        prev=max(z,e)
        assert d["score_ns"]==z-a and d["overlap_ns"]==max(0,min(z,e)-max(a,c))
        for key in ("cuda_ms","score_ns","overlap_ns"):total[mb,g,key].append(d[key])
    for s in read(raw/"summary.csv"):
        mb=int(s["mib"])
        def val(k): return sum(median(total[mb,t,k]) for t in range(88))
        cuda=val("cuda_ms")
        score=val("score_ns")/1e6
        rx=val("overlap_ns")/1e6
        if not mb:base=cuda
        expected=dict(score_ms=cuda,core_ms=score,intersect_ms=rx,overlap_pct=100*rx/score,increase_pct=100*(cuda/base-1),groups=88)
        for k,x in expected.items():assert isclose(float(s[k]),x,abs_tol=1e-10)
        print(mb,"MiB",expected,"trial samples with any core overlap",sum(v>0 for g in range(88) for v in total[mb,g,"overlap_ns"]),"/440")
    print("PASS 88 groups, 1760 events, 1280 final keys including 1216 hits. Endpoints span sampled CTAs, not all memory operations.")

if __name__=="__main__":
    assert __debug__
    overlap()
