"""Validate GPU outputs, clock repetitions and randomized shard order. CPU only."""
from isolated import *
def verify_gpu(run):
    path=E/"results"/run
    info=manifest(path)
    archive=path/"raw"
    for key in ("answers.npz","cost.csv","stdout.log"):
        verify(info,archive/key)
    fixed=np.load(ROOT/"build/tier30/spann/staged/p35.npz")["answers"]
    gt=np.load(ROOT/"build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    m=json.loads((E/"results/owners-001/raw/summary.json").read_text())["batches"]
    records={(r["rep"],r["lo"]):r for r in m}
    assert len(records)==32
    ref=np.load(archive/"answers.npz")
    assert int(ref["peak"])<7*2**30
    source=rows(archive/"cost.csv")
    assert len(source)==288
    seed=np.random.default_rng(2000)
    answers=[];cases=[]
    for lo in range(0,1024,64):
        for rep in (0,1):
            r=records[rep,lo]
            i=r["i"]
            ix=rep*1024+lo
            actual=fixed[ix:ix+64]
            hits=int((actual[:,:,None]==gt[lo:lo+64,None,:]).any(2).sum())
            assert (np.diff(np.sort(actual,axis=1),axis=1)>0).all() and hits==r["hits"]
            answers.append(actual);cases.append([i,rep,lo,0,0,hits])
            for j in range(3):
                for s in seed.permutation([32,128,512]):
                    z=source.pop(0)
                    head=[int(z[k]) for k in ("i","rep","lo","pages","lists","records","distinct","pairs","shards","j")]
                    assert head==[i,rep,lo,r["n"],r["lists"],r["records"],r["distinct"],r["pairs"],s,j]
                    clocks=np.array([float(v) for k,v in z.items() if k.endswith("_ms")])
                    assert len(clocks)==10 and np.isfinite(clocks).all() and min(clocks)>0
                    answers.append(actual);cases.append([i,rep,lo,s,j,hits])
    assert not source and np.array_equal(cases,ref["cases"]) and np.array_equal(np.vstack(answers),ref["answers"])
    assert sum(r["hits"] for r in m)==19470
    files=dict(info["source_versions"]["sha256"])
    sourcekey=next(k for k in files if k.endswith("E020_return-path/code/gpu.py"))
    candidates=[ROOT/sourcekey]+list((E/"configs").rglob("*.py"))
    implementation=next(p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest()==files[sourcekey])
    code=implementation.read_text()
    if run=="gpu-002":
        assert "cp.isfinite(cache.view('f2')).all()" in code
        assert code.index("cache=gpu.landed")<code.index("poison((n,)")
        assert "(cache,*work[1:])" in code
    if run=="gpu-001":
        assert "hot(grid,(256,),work)" in code
    print("PASS",run,len(cases),"cases,",len(ref["answers"]),"ordered Top-10, peak",int(ref["peak"]),
          "bytes, source",implementation.relative_to(E),"hot",("excluded" if run=="gpu-001" else "clean proxy"))
if __name__=="__main__":
    for run in sys.argv[1:]:verify_gpu(run)
