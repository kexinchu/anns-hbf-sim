from pathlib import Path
from time import perf_counter_ns
import sys,json
import cupy as cp
import numpy as np
import cuvs
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"laion-ivf-rabitq/tier-frontier"))
from spann30_query import Search
cfg=json.loads((here.parent/"configs/paired.json").read_text())
raw=np.load("experiments/E011_gpu-delivery/results/paired-001/raw/batches.npz")
perm=np.lexsort((raw["data"][:,0],raw["data"][:,3]))
d={k:x[perm].reshape(5,512)[1] for k,x in zip(raw["columns"],raw["data"].T)}
assert raw["arms"][1]=="single" and (d["trace_index"]==np.arange(512)).all()
np.testing.assert_allclose(raw["media_ms"][perm].reshape(5,512,2,3)[1,:,1,2],
        .020+64/3e6+d["sink_ticks"]*d["pages"]/3e9,atol=1e-10,rtol=0.)
q=np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
s=Search(Path("build/tier30/spann"),route_only=True)
stream=cp.cuda.Stream(non_blocking=True)
write=cp.RawModule(code=(here/"receive.cu").read_text()).get_function("receive")
buf=cp.empty((int(d["pages"].max())*256,4),"u4")
rng=np.random.default_rng(cfg["seed"])
names=["serial","bulk","limit96","limit48"]
orders=[rng.permutation(len(names)) for _ in range(256)]
timing=[]
heads=[]
masks=[]
initial=[]
events=[cp.cuda.Event(),cp.cuda.Event()]
print("cuvs",cuvs.__version__,"cupy",cp.__version__,"numpy",np.__version__,"cuda",cp.cuda.runtime.runtimeGetVersion(),flush=True)
def trial(i,j):
    n=int(d["pages"][i])
    next_batch=(i+1)%256
    grid=cfg["grid"][j] or n
    seed=np.uint32(i*4+j)
    t0=perf_counter_ns()
    events[0].record(stream)
    write((grid,),(256,),(buf,seed,np.uint32(n)),stream=stream)
    events[1].record(stream)
    if j==0:
        stream.synchronize()
    plan=s.route(q[next_batch*4:next_batch*4+4],35) if next_batch else None
    stream.synchronize()
    elapsed=(perf_counter_ns()-t0)/1e6
    return plan,elapsed,cp.cuda.get_elapsed_time(*events)
for i in range(cfg["warmups"]):
    trial(i,i%4)
for rep in range(2):
    initial.append(s.route(q[:4],35)["route_ms"])
    for batch in rng.permutation(256):
        idx=int(batch+256*rep)
        pages=int(d["pages"][idx])
        for k,j in enumerate(orders[batch][::(-1 if rep else 1)]):
            plan,elapsed,gpu_ms=trial(idx,j)
            if plan is not None:
                assert np.all(plan["rank"]<len(s.ids))
                assert np.all(np.diff(np.sort(plan["rank"],axis=1),axis=1)>0)
                heads.append(plan["rank"])
                masks.append(plan["active"])
            else:
                heads.append(np.zeros((4,35),"u4"))
                masks.append(np.zeros((4,35),bool))
            free,total=cp.cuda.runtime.memGetInfo()
            assert total-free<=7*2**30
            timing.append([idx,j,k,pages,elapsed,gpu_ms,plan["route_ms"] if plan is not None else 0,total-free])
            # Inspect both ends and interior after the timed segment.
            cells=np.array([0,1,pages*127,pages*256-1],dtype="u4")
            actual=buf[cp.asarray(cells)].get()
            v=(cells^np.uint32(idx*4+j))*np.uint32(2654435761)
            assert np.array_equal(actual,np.column_stack((v,v^np.uint32(0xa500aa55),~v,v*np.uint32(8191))))
    print("completed pass",rep,flush=True)
np.savez_compressed(Path(sys.argv[1])/"batches.npz",data=timing,heads=heads,active=masks,initial=initial,arms=names,
    columns=["trace_index","path","order","pages","wall_ms","write_gpu_ms","route_ms","peak_bytes"])
# Complete and free CUDA/CAGRA resources before interpreter teardown.
cp.cuda.runtime.deviceSynchronize()
del s,events,stream,write,buf
import gc
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
print("All GPU resources released before shutdown",flush=True)
