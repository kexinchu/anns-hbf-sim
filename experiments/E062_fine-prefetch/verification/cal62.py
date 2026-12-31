"""T231: verify address epochs, query/record multiplicity, scoring and CUDA samples."""
from base62 import *
from reference import OLD, H
from statistics import median, mean
from gpu_review import controls
from scoring import measured
import hashlib

SQ=ROOT/"build/e062-cal/cal-gpu-001"
GPU=RES/"cal-gpu-001/raw"
SCORE=RES/"cal-score-001/raw"
PRICE=RES/"cal-price-001/raw"

def pinned(raw):
    rec=manifest(raw.parent)
    assert rec["status"]=="completed" and rec["environment"]["resource"]=="gpu"
    for file,h in load(raw/"inputs.json").items():
        assert digest(Path(file))==h

def commands():
    pinned(GPU)
    meta=load(GPU/"checks.json")
    assert meta["pairs_per_pass"]==49_491_635 and len(meta["sq"])==4
    trials=controls(GPU)
    old=np.load(source(OLD/"host-routegemm-002/raw/ranks.npz"))
    size=np.load(source(OLD/"design-layout-001/raw/ranges.npz"))["count"].ravel()
    original=np.load(E39.parent/"gpu/device-001/production.npz")
    assert np.array_equal(original["sizes"],size)
    for k in (4,64):
        gs=spec(k)
        assert gs==ints(GPU/f"plan{k}.csv")
        for r in (0,1):
            f=SQ/f"k{k}/commands{r}.bin"
            assert digest(f)==meta["sq"][str(f)]==expected_digest(gs,r,f)
            ranks=old[f"p{r}"]
            assert np.array_equal(original["rank"][16*r:16*(r+1),:,:93].reshape(-1,93),ranks[:,:93])
            pairs=0
            for b in range(16):
                heads=ranks[64*b:64*(b+1)]
                index=np.hstack((heads[:,:93],heads[:,:38]+H))
                counts=np.bincount(index.ravel(),minlength=2*H)
                ids=np.flatnonzero((counts>0)&(size>0))
                pages=(size[ids]+3)//4
                offset=pages.cumsum()-pages
                before=np.zeros_like(offset)
                for g in [v for v in gs if v["batch"]==b]:
                    end=g["within"]+g["pages"]
                    after=np.minimum(size[ids],4*np.maximum(0,end-offset))
                    pairs+=int(np.dot(after-before,counts[ids]))
                    before=after
                    for t in range(-1,6):
                        assert trials[k,r,b,g["group"],t][0]==g["pages"]
                assert np.array_equal(before,size[ids])
            assert pairs==49_491_635
            print(k,r,"physical pages, addresses and epochs",N,"weighted pairs",pairs,digest(f))
    assert len(trials)==(713+48)*2*7
    print("PASS",len(trials),"control measurements including warmups",meta["bytes_used"],"fixture bytes")

def scores():
    pinned(SCORE)
    s=load(SCORE/"stats.json")
    assert s["hits"]==[9742,9742] and s["cuts"]==[4,64]
    assert s["slot_bytes"]==4*2**30 and s["scratch_bytes"]==1800*2**20
    fixture=load(source(GPU/"checks.json"))["bytes_used"]
    peak=s["peak_bytes"]+fixture+40*2**20
    assert peak<7*2**30
    print("peak score",s["peak_bytes"],"+ control",fixture,"+40 MiB second queues =",peak,"remaining MiB",(7*2**30-peak)/2**20)
    legacy=source(E39/"score-004/raw/source/experiments/E039_gpu-ftl-sg3/code/score.cu").read_text()
    assert (SCORE/"profile.cu").read_text()==legacy.replace("dst=c.y%524288;","dst=i;")
    checks={(int(v["slots"]),int(v["rep"]),int(v["batch"])):v for v in read(SCORE/"checks.csv")}
    detailed=np.load(SCORE/"keys.npz")
    raw=np.load(source(E39/"score-004/raw/keys.npz"))
    truth=np.load(ROOT/C["truth"])[256:1280]
    assert len(checks)==len(detailed.files)==64 and s["checked_keys"]==40960
    for k in (4,64):
        for r in (0,1):
            hits=0
            for b in range(16):
                keys=detailed[f"c{k}_keys{16*r+b:02}"]
                ref=raw[f"keys{16*r+b:02}"]
                assert keys.dtype==np.uint64 and keys.shape==(64,10)
                assert np.array_equal(keys,ref)
                assert hashlib.sha256(keys).hexdigest()==checks[k,r,b]["sha"]
                hit=int((keys.astype("<u4")[:,:,None]==truth[64*b:64*b+64,None,:]).any(2).sum())
                assert hit==int(checks[k,r,b]["hits"])
                hits+=hit
            assert hits==9742
            print("graded keys",k,r,hits,"/10240")
    samples=read(SCORE/"scores.csv")
    obs=measured(SCORE)
    assert len(samples)==3*len(obs)==(713+48)*2*3
    for w in samples:
        k,r,b,j,idx,num,epoch=[int(w[f]) for f in ("slots","rep","batch","group","position","pages","epoch")]
        assert [4,64][idx^(b%2)^r]==k
        g=spec(k)[epoch-1]
        assert (b,j,num)==(g["batch"],g["group"],g["pages"])
    print("PASS",len(samples),"score observations,",s["checked_keys"],"ordered keys")

if __name__=="__main__":
    assert __debug__
    if not sys.argv[1:] or "gpu" in sys.argv[1:]:commands()
    if not sys.argv[1:] or "score" in sys.argv[1:]:scores()
