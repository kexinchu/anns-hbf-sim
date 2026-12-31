"""Post-hoc sensitivity, fixed scored IDs and compute, variable queue depth."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0,"experiments/E001_media-crossover/code")
from replay import engine, ranges

EXP=Path("experiments/E005_online-budget")
raw=np.load(EXP/"results/online-001/raw/batches.npz")
stats=dict(zip(raw["columns"],raw["data"].T))
heads, masks=raw["heads"],raw["active"]
off=np.load("build/tier30/spann/directory.npz")["offsets"]
rate=3072
depths=[64,256,512,4096,20000]
cache={}
with TemporaryDirectory() as tmp:
    sim=engine(Path(tmp))
    samples=[]
    for rank,active in zip(heads,masks):
        unique=np.unique(rank[active])
        assert np.all(unique>=0)
        key=unique.tobytes()
        if key not in cache:
            start,end=ranges(off[unique],off[unique+1])
            cache[key]=[sim(start.ctypes.data,end.ctypes.data,len(start),d,rate)/(rate*3e6)
                        for d in depths]
        samples.append(cache[key])
wait=np.array(samples)
np.testing.assert_allclose(wait[:,-1],stats["hbf_ms"],rtol=0,atol=1e-10)
np.savez_compressed(EXP/"analysis/hardware-samples.npz", wait=wait, depths=depths)
summary=[]
for i,arm in enumerate(raw["arms"]):
    chosen=stats["arm"]==i
    base=(stats["route_ms"]+stats["publish_ms"]+stats["score_ms"])[chosen]
    for k,d in enumerate(depths):
        media=wait[chosen,k]
        t=base+media
        summary.append(dict(path=arm,qd=d,wait_ms=media.mean(),mean_ms=t.mean(),
                            p99_ms=np.percentile(t,99),conditional_qps=4000/t.mean()))
with (EXP/"analysis/hardware.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=summary[0])
    w.writeheader()
    w.writerows(summary)
print("Nominal wait matched all",len(wait),"observations, unique sets",len(cache))
