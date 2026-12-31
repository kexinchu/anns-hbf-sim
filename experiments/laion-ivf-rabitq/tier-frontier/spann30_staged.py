"""Serial SPANN requests on actual postings with host-file fixture pauses outside each block."""
import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from spann30_query import B,K,Search,save_results
from spann30_media import demand_ms


def known_demands(root,probes):
    heads={}
    waits={}
    for p in probes:
        with np.load(root/f"p{p}.npz") as raw:
            offsets, lists, data=raw["offsets"],raw["page_lists"],raw["data"]
            for index,r in enumerate(data):
                arr=lists[offsets[index]:offsets[index+1]]
                heads.setdefault(int(r[1]),set()).update(arr)
                waits[arr.astype("u4",copy=False).tobytes()]=r[5]
    return heads,waits


def gap(wait_ms):
    deadline=perf_counter_ns()+round(wait_ms*1e6)
    while perf_counter_ns()<deadline:
        pass


def extend_fixture(service,uniq,slots,missing):
    # Keep the originally selected route even if GPU graph tie breaking selects a
    # list absent from the offline fixture. Append only that real list in reserve.
    pages=int(slots[-1])
    lookup=dict(zip(uniq,slots[:-1]))
    for h in sorted(missing):
        length=int(service.offsets[h+1]-service.offsets[h])
        lookup[h]=pages
        a=pages*4096
        end=(pages+length)*4096
        if end>len(service.host):
            return service.fill([{"unique":np.array(sorted(set(uniq)|missing),dtype="u4")}])
        target=service.host[a:end]
        if os.preadv(service.fd,[target],int(service.offsets[h])*4096)!=len(target):
            raise IOError("short posting")
        service.device[a:end].set(target)
        pages+=length
    keys=np.array(sorted(lookup),dtype="u4")
    return keys,np.array([*(lookup[k] for k in keys),pages],dtype="i4")


def bench(root,output,probes,repeats,width):
    q=np.load("build/laion-ivf/graph-v1/query.npy")[:1024]
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    service=Search(root,resident_fixture=True)
    offline,waits=known_demands(root,probes)
    rng=np.random.default_rng(123871)
    logs={p:[] for p in probes}
    saved=[]
    fallbacks=0
    for rep in range(repeats):
        groups=np.array_split(rng.permutation(np.arange(0,len(q),B)),(len(q)//B+width-1)//width)
        for gi,group in enumerate(groups):
            # Prepare a superset of real payloads. The serving graph subsequently chooses
            # every head again, scores only its own requested lists and pays fresh HBF service.
            superset=set()
            for lo in group:
                superset.update(offline[lo])
                superset.update(service.route(q[lo:lo+B],max(probes)+32)["unique"])
                for p in probes:
                    superset.update(service.route(q[lo:lo+B],p)["unique"])
            uniq,slot=service.fill([{"unique":np.array(sorted(superset),dtype="u4")}])
            completed=[]
            for p in rng.permutation(probes):
                order=rng.permutation(group)
                # Warm the same policy on other batches of the block before starting
                # it after the offline disk read; timed batches always follow serially.
                for w,j in enumerate([*order[-2:],*order]):
                    batch=q[j:j+B]
                    plan=service.route(batch,int(p))
                    needed=plan["unique"]
                    absent=set(needed).difference(superset)
                    if absent:
                        uniq,slot=extend_fixture(service,uniq,slot,absent)
                        superset.update(absent)
                        fallbacks+=1
                    key=needed.astype("u4",copy=False).tobytes()
                    if key not in waits:
                        waits[key]=demand_ms(service.offsets[needed],service.offsets[needed+1])
                    wait=waits[key]
                    gap(wait)
                    answer,score=service.score(plan,uniq,slot)
                    if w<2:
                        continue
                    hits=(answer[:,:,None]==gt[j:j+B,None,:]).any(1).sum()
                    row=(rep,int(j),hits,plan["route_ms"],score,wait,int(plan["pages"].sum()),
                         int(bool(len(needed))),len(plan["owner"]),int(plan["counts"].sum()))
                    completed.append((p,row,answer,plan))
            for p,row,ans,plan in completed:
                lo=row[1]
                logs[p].append(row)
                saved.append((rep,lo,p,ans,plan["rank"],plan["unique"],plan["active"]))
                if gi==0 and lo==group[0]:
                    service.audit(q[lo:lo+B],plan,uniq,slot,ans)
            if gi%4==0:
                print("repeat",rep+1,"block",gi+1,"/",len(groups),"peak GiB",round(service.peak/2**30,3),
                      "extra fixture reads",fallbacks,flush=True)
        print("pass",rep+1,"complete",flush=True)
        for p in probes:
            arr=np.asarray(logs[p][-len(q)//B:])
            print(p,round(arr[:,2].sum()/(len(q)*K),6),round(len(q)*1e3/arr[:,3:6].sum(),1),flush=True)
    output.mkdir(exist_ok=True,parents=True)
    save_results(output,logs,saved,len(q),repeats,service.peak)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="staged")
    parser.add_argument("--root",type=Path,default=Path("build/tier30/spann"))
    parser.add_argument("--repeat",type=int,default=2)
    parser.add_argument("--block",type=int,default=8)
    parser.add_argument("--probes",type=int,nargs="+",default=[8,16,24,28,30,31,32,33,34,35,36,38,40,44,48,56,64,96])
    a=parser.parse_args()
    bench(a.root,a.root/a.output,a.probes,a.repeat,a.block)
