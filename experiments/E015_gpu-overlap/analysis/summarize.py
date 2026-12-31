"""Compare identical two-stage measurements and replace only those stages in E011."""
import csv,sys
from pathlib import Path
import numpy as np

exp=Path(__file__).resolve().parents[1]
z=np.load(exp/"results"/sys.argv[1]/"raw/batches.npz")
r=np.load("experiments/E011_gpu-delivery/results/paired-001/raw/batches.npz")
ref=np.load("build/tier30/spann/staged/p35.npz")
a=np.lexsort((r["data"][:,0],r["data"][:,3]))
e={k:x[a].reshape(5,512)[1] for k,x in zip(r["columns"],r["data"].T)}
b=np.lexsort((z["data"][:,0],z["data"][:,1]))
d={k:x[b].reshape(4,512) for k,x in zip(z["columns"],z["data"].T)}
assert (d["pages"]==e["pages"]).all() and (d["trace_index"]==np.arange(512)).all()
assert (d["order"][:,:256]+d["order"][:,256:]==3).all()
assert d["peak_bytes"].max()<=7<<30
mask=z["active"][b].reshape(4,2,256,4,35)[:,:,:255]
heads=z["heads"][b].reshape(mask.shape[0],2,256,4,35)[:,:,:255]
gold=ref["selected_heads"].reshape(2,256,4,35)[:,1:]
valid=ref["active"].reshape(2,256,4,35)[:,1:]
def selected(x,y):
    return np.sort(np.where(y,x,-1),axis=-1)
diff=(heads!=gold).any(-1)
changed=(selected(heads,mask)!=selected(gold,valid)).any(-1)
# At every batch, finish submission, then wait until the first page can return.
# In W2 start next routing with the receiver. In W1 pay the same next routing
# after the current score. W1 latency uses the time for that query's own route.
transport=e["map_ms"]+e["sq_ms"]+.020+64/3e6
post=e["cq_ms"]+e["score_ms"]
rows=[]
spans=[]
draws=np.random.default_rng(15015).multinomial(256,[1/256]*256,size=5000)
def boot(v):
    return draws@v.mean(0)/256
for j,name in enumerate(z["arms"]):
    wall=d["wall_ms"][j].reshape(2,256)
    route_next=d["route_ms"][j].reshape(2,256)
    pre=transport.reshape(2,256)+(.01 if j else 0.)
    cost=pre+wall+post.reshape(2,256)
    total=cost.copy()
    total[:,0]+=z["initial"]
    spans.append(total)
    if j==0:
        # The next route was measured immediately after the receiver. Move it
        # back to the query it belongs to for serial latency accounting.
        latency=cost-route_next
        latency[:,0]+=z["initial"]
        latency[:,1:]+=route_next[:,:255]
        assert np.isclose(total.sum(),latency.sum())
    else:
        latency=total.copy()
        latency[:,1:]+=wall[:,:255]+post.reshape(2,256)[:,:255]
    ci=np.percentile(boot(spans[0])/boot(total),[2.5,97.5])
    rows.append(dict(arm=name,wall_ms=wall.mean(),route_next_ms=route_next[:,:255].mean(),
        write_event_ms=d["write_gpu_ms"][j].mean(),gain_stage_us=(d["wall_ms"][0].mean()-wall.mean())*1000,
        route_changed=diff[j].sum(),lists_changed=changed[j].sum(),
        qps=4000/total.mean(),retention=spans[0].mean()/total.mean(),lo=ci[0],hi=ci[1],
        mean_ms=latency.mean(),p99_ms=np.percentile(latency,99),peak_gib=d["peak_bytes"][j].max()/2**30,
        physical_gbs=e["pages"].sum()*4096/total.sum()/1e6,useful_gbs=e["distinct_ids"].sum()*1024/total.sum()/1e6))
    print(name,round(rows[-1]["qps"],2),round(rows[-1]["p99_ms"],3),rows[-1]["lists_changed"])
output="overlap.csv" if sys.argv[1]=="overlap-001" else sys.argv[1]+".csv"
with (exp/"analysis"/output).open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
