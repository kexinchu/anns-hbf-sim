"""T025 addendum. CPU-only audit of the exploratory receive-rate sensitivity."""
import csv
import ctypes as C
import hashlib
import subprocess
import tempfile
import zlib
from recompute import EXP, HERE, E10, PRIOR, fetch
import numpy as np

raw = fetch("paired-001",256)
with (EXP/"analysis/receiver.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows)==39
csv_data = {(r.pop("arm"),int(r.pop("receive_gbs"))):{k:float(x) for k,x in r.items()} for r in rows}
assert len(csv_data)==39
rates = [250,320,384,448,480,512,544,576,640,768,1024,1536,3072]
names = ["full","single","copy20"]
ix = [0,1,4]
pages = raw["pages"][ix]
wire = pages*4096
cost = sum(raw[k][ix] for k in ["route_ms","map_ms","sq_ms","cq_ms","score_ms"])
first = .020+4096/192e6
B = np.random.default_rng(25026).integers(0,256,(5000,256))
def boot(v):
    return ((v[:256]+v[256:])*.5)[B].mean(axis=1)
for rate in rates:
    tick = round(4096*3000/rate)
    effective = 4096*3000/tick
    service = cost + first + wire/effective/1e6
    for i,name in enumerate(names):
        row = csv_data[name,rate]
        wait = service[i]-cost[i]
        total = service[i]
        assert row["wait_ms"] >= wait.mean() - 1e-12
        # All table fields up to 640 GB/s from address-independent busy-port bound.
        if rate<=640:
            target = dict(effective_gbs=effective,qd=20000,wait_ms=wait.mean(),qps=2048000/total.sum(),
                          p99_ms=np.quantile(total,.99),retention=service[0].sum()/total.sum(),
                          margin_us=(service[0].mean()/.9-total.mean())*1e3,
                          busy_gbs=wire[i].sum()/wait.sum()/1e6,e2e_gbs=wire[i].sum()/total.sum()/1e6)
            assert row.keys()==target.keys()
            for k,v in target.items(): np.testing.assert_allclose(row[k],v,atol=1e-9,rtol=0)
        else:
            # Check units, throughput arithmetic and ratios at non-busy points.
            mean = cost[i].mean()+row["wait_ms"]
            qps = 4000/mean
            np.testing.assert_allclose([row["qd"],row["effective_gbs"],row["qps"],row["retention"],
                row["busy_gbs"],row["e2e_gbs"],row["margin_us"]],[20000,effective,qps,
                qps/csv_data["full",rate]["qps"],wire[i].mean()/row["wait_ms"]/1e6,
                wire[i].mean()/mean/1e6,1000*(4000/csv_data["full",rate]["qps"]/.9-mean)],atol=1e-9,rtol=0)
    if rate in (480,512):
        ratio = boot(service[0])/boot(service[1])
        print(rate,"QPS",4000/service.mean(1),"retention",service[0].mean()/service.mean(1),
              "CI",np.quantile(ratio,[.025,.975]),"margin us",1e3*(service[0].mean()/.9-service[1].mean()),
              "pass ratios",service[0].reshape(2,256).mean(1)/service[1].reshape(2,256).mean(1),flush=True)
delta_M = (wire[1]-wire[0]/.9)/1e6
delta_t = ((cost[0]+first)/.9-cost[1]-first)
print("busy-port crossover",delta_M.mean()/delta_t.mean(),"GB/s")
print("analytical coefficients",delta_t.mean(),delta_M.mean())
print("bt analytic crossover quantiles",np.quantile(boot(delta_M)/boot(delta_t),[.025,.975]),flush=True)
with tempfile.TemporaryDirectory(dir=HERE) as temp,(PRIOR/"addresses.z").open("rb") as f:
    lib = str(HERE / temp / "ref.so")
    subprocess.run(["g++","-std=c++17","-O3","-Werror","-Wall","-Wextra","-shared","-fPIC",
                    str(HERE/"independent.cpp"),"-o",lib],check=True)
    heap = C.CDLL(lib).check_wait
    heap.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_int64]
    heap.restype = C.c_int64
    for i,source in enumerate(["replica","tuple","singleton20"]):
        j = list(E10["names"]).index(source)
        cache = {}
        sampled = {0,19,117,255,258,327,511,int(pages[i].argmax()),int(pages[i].argmin())}
        idle = []
        for k,(lo,hi) in enumerate(E10["address_spans"][:,j]):
            f.seek(lo)
            x = np.cumsum(np.frombuffer(zlib.decompress(f.read(hi-lo)),"<i4"),dtype="<i4")
            expected = raw["hashes"][ix[i],k,0]
            assert len(x)==pages[i,k] and hashlib.sha256(x).hexdigest()==expected
            if expected not in cache:
                cache[expected] = [heap(x.ctypes.data,len(x),20000,t) for t in (25600,24000)]
            assert cache[expected] == [60064000+len(x)*t for t in (25600,24000)]
            if k in sampled:
                assert heap(x.ctypes.data,len(x),20000,19200) == 60064000+len(x)*19200
                idle.append((heap(x.ctypes.data,len(x),20000,4000)-60064000-4000*len(x))/3e6)
        print(source,"heap distinct",len(cache),"480,512 proven all 512 batches. Sampled 640,3072",sorted(sampled),
              "high rate idle us",np.round(idle,3),flush=True)
