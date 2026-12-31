"""Shared input helpers for independent E018 checks. No production imports."""
from pathlib import Path
from collections import defaultdict
import csv, json, hashlib
import numpy as np
E=Path("experiments/E018_streaming-slots")
OLD=E.parent/"E016_batch-flow/results"
PREV=E.parent/"E017_accelerator-scaling"
SP=Path("build/tier30/spann")
RUNS={"geometric":"gpu-001","boundary":"edge-001"}
GRID=json.loads((E/"configs/grid.json").read_text())
MIB=GRID["chunks_mib"]+[4096]
HERE=E/"verification"
GIB=2**30
def raw(name):
    return E/"results"/name/"raw"
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def provenance(names):
    seen={}
    for name in names:
        r=json.loads((raw(name).parent/"run.json").read_text())
        assert r["status"]=="completed" and r["exit_code"]==0
        assert r["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
        for table in (r["source_versions"]["sha256"],r["dataset"]["sha256"],r["raw_sha256"]):
            for p,digest in table.items():
                if p not in seen:
                    with open(p,"rb") as f:seen[p]=hashlib.file_digest(f,"sha256").hexdigest()
                assert digest==seen[p],(name,p)
        if "fixture" in r["environment"]:
            p,sz,time=r["environment"]["fixture"]
            stat=Path(p).stat()
            assert (stat.st_size,stat.st_mtime_ns)==(sz,time)
    print("SHA256",len(seen),"files",names,flush=True)
def group_data(g):
    z=np.load(OLD/RUNS[g]/"raw/trace.npz")
    d=z["data"].astype("i8")
    ix={}
    nominal=d[:,22] if g=="boundary" else d[:,2]
    for b in GRID[g]:
        ids=np.flatnonzero((nominal==b)&(d[:,3]==0))
        order=(d[ids,0]*1024+d[ids,1]).argsort()
        ids=ids[order].reshape(2,-1)
        assert (d[ids,0]==np.array([[0],[1]])).all()
        assert (d[ids,1]==np.arange(0,1024,b)).all()
        assert (d[ids,2]==np.minimum(b,1024-d[ids,1])).all()
        assert d[ids,2].sum()==2048 and d[ids,16].sum()==19470
        ix[b]=ids
    base=int(d[:,18].max()-sum(z["fixed_buffers"]))
    assert base==dict(geometric=1053422080,boundary=1036644864)[g]
    return d,ix,base
def work(g):
    z=np.load(raw("work-001")/f"work-{g}.npz")
    a=z["counts"]
    out={}
    for j,m,t,b,i,r in z["index"]:
        x=a[i:i+t*b].reshape(t,b)
        assert x.sum()==r and (j,m) not in out
        out[j,m]=x
    return out
def gpu_cost():
    table=defaultdict(list)
    for z in rows(raw("gpu-001")/"cost.csv"):
        x={k:(float(v) if k.endswith("_ms") else int(v)) for k,v in z.items()}
        table[x["rep"],x["lo"],x["nominal"],x["mib"]].append(x)
    return table
