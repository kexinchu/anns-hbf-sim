"""Exploratory change of receiving port only. Keep measured compute and control."""
from pathlib import Path
import csv,ctypes as ct,hashlib,subprocess,tempfile,zlib
import numpy as np
D=Path(__file__).resolve().parents[1]
E10=D.parent/"E010_partial-layout/results/partial-001/raw"
layout=np.load(E10/"replay.npz")
z=np.load(D/"analysis/stages.npz")
# Decimal GB/s. The simulated clock is 1/3000 ns per tick.
rates=[250,320,384,448,480,512,544,576,640,768,1024,1536,3072]
ticks=[round(4096*3000/r) for r in rates]
tables=[]
with tempfile.TemporaryDirectory() as tmp,(E10/"addresses.z").open("rb") as f:
    lib=str(Path(tmp)/"s.so")
    subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-I",str(D.parent/"laion-ivf-rabitq/tier-frontier"),str(D/"code/sink.cpp"),"-o",lib],check=True)
    sim=ct.CDLL(lib).deliver
    sim.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_ulonglong]
    sim.restype=ct.c_longlong
    for name,source in [("full","replica"),("single","tuple"),("copy20","singleton20")]:
        j=list(layout["names"]).index(source)
        arm=list(z["arms"]).index(name)
        cache={}
        data=[]
        for i,(a,b) in enumerate(layout["address_spans"][:,j]):
            key=layout["page_sha256"][i,j]
            if key not in cache:
                f.seek(a)
                pages=np.cumsum(np.frombuffer(zlib.decompress(f.read(b-a)),"<i4"),dtype="<i4")
                assert hashlib.sha256(pages).hexdigest()==key
                assert abs(sim(pages.ctypes.data,len(pages),20000,0)/3e9-layout["wait_ms"][i,j,2])<1e-9
                cache[key]=[sim(pages.ctypes.data,len(pages),20000,t)/3e9 for t in ticks]
            data.append(cache[key])
        media=np.asarray(data).T
        assert np.all(np.diff(media,axis=0)<=1e-9)
        comp=z["pre"][arm]+z["post"][arm]
        times=media+comp[None,:]
        if arm==0:baseline=times
        for rate,tick,wait,service,full in zip(rates,ticks,media,times,baseline):
            tables.append(dict(arm=name,receive_gbs=rate,effective_gbs=4096*3000/tick,qd=20000,
                wait_ms=wait.mean(),qps=4000/service.mean(),p99_ms=np.percentile(service,99),
                retention=full.mean()/service.mean(),margin_us=(full.mean()/.9-service.mean())*1000,
                busy_gbs=z["wire"][arm].sum()/wait.sum()/1e6,e2e_gbs=z["wire"][arm].sum()/service.sum()/1e6))
        print(name,"physical address sets",len(cache),flush=True)
with (D/"analysis/receiver.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=tables[0]);w.writeheader();w.writerows(tables)
