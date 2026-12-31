"""E012 fixed p35 page reconstruction and closed-loop service replay. CPU only."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from pipeline import CLOCK, COLS, build_engine, rolling, replay

EXP=Path("experiments/E012_bandwidth-prefetch")
SP=Path("build/tier30/spann")
E4=Path("experiments/E004_single-copy-layout/results/layout-001/raw")
E9=Path("experiments/E009_aligned-replica/results/paired-001")
CFG=json.loads((EXP/"configs/replay.json").read_text())
N=CFG["n"]
QD=CFG["depths"]
ORDERS=CFG["orders"]
WINS=CFG["windows"]
NB=CFG["batches_per_pass"]*CFG["passes"]
ROWS=CFG["batch"]*CFG["batches_per_pass"]
assert (N,NB,ROWS,ORDERS,QD,WINS)==(30000000,512,1024,["ascending","bank"],[512,4096,20000],[1,2,4])
assert [CFG[k] for k in ("channels","banks","page_bytes","vector_bytes","sense_ticks","tx_ticks","ticks_per_ms")]==[16,20000,4096,1024,60000,64,CLOCK]
assert not sys.flags.optimize


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def sources(out):
    record=json.loads((E9/"run.json").read_text())
    assert record["status"]=="completed" and record["exit_code"]==0
    files = [E9/"raw/batches.npz",E9/"raw/aligned.npz",E4/"input-sha256.json",E4/"layout.npz",
             SP/"directory.npz", SP/"staged/p35.npz", SP/"posting_ids.i32",
             Path("build/laion-ivf/scale/data/30m.gt.npy"),Path("build/laion-ivf/graph-v1/query.npy")]
    fingerprints = {str(path):sha(path) for path in files}
    old = {**record["raw_sha256"],**record["dataset"]["sha256"]}
    assert all(old[k]==v for k,v in fingerprints.items())
    fingerprints[str(E9/"run.json")]=sha(E9/"run.json")
    (out/"inputs.json").write_text(json.dumps(fingerprints,indent=2)+"\n")


def slot_map(ids,ro):
    signature=np.full(N,(1<<51)-1,dtype="u8")
    assert len(ro)<(1<<17) and len(ids)==ro[-1] and ids.min()>=0 and ids.max()<N
    for head in reversed(range(len(ro)-1)):
        m=ids[ro[head]:ro[head+1]]
        assert np.all(np.diff(m)>0) and np.all((signature[m]&131071)==131071)
        signature[m]=(signature[m]>>17)|(head<<34)
    order=np.argsort(signature,kind="stable").astype("i4")
    slot=np.empty_like(order)
    slot[order]=np.arange(N,dtype="i4")
    assert hashlib.sha256(slot).hexdigest()==json.loads((E4/"input-sha256.json").read_text())["tuple-slot"]
    return slot


def reorder(a):
    # Stable within a bank. Each layer emits at most one page per bank, with
    # banks of highest total demand earlier in each layer, ties by bank ID.
    b=a%20000
    count=np.bincount(b,minlength=20000)
    bel=np.argsort(b,kind="stable")
    banks=b[bel]
    rank=np.arange(len(b))-(np.cumsum(count)-count)[banks]
    peak=int(count.max())
    key=(peak+1)*rank+(peak-count[banks])
    order=bel[np.argsort(key,kind="stable")]
    reordered=np.ascontiguousarray(a[order],dtype="<i4")
    np.testing.assert_array_equal(np.sort(reordered),a)
    # Earliest release of the jth job on a bank is j*sense. All its jobs
    # from j onward must still traverse the parent channel at or after then.
    ch=count.reshape(-1,16)
    bottleneck=max(j*60000+64*int(np.maximum(ch-j+1,0).sum(0).max()) for j in range(1,peak+1))
    credits=np.array([((len(a)+q-1)//q)*60064 for q in QD],dtype="i8")
    return reordered,np.maximum(credits,bottleneck)/CLOCK,peak,int(ch.sum(0).max())


def reconstruct(out):
    e9=dict(np.load(E9/"raw/batches.npz"))
    aligned=dict(np.load(E9/"raw/aligned.npz"))
    raw=dict(np.load(SP/"staged/p35.npz"))
    perm=e9["data"][:,0].argsort()
    d={name:col[perm] for name,col in zip(e9["columns"],e9["data"].T)}
    np.testing.assert_array_equal(d["trace_index"],np.arange(NB))
    for j,key in enumerate(["repeat","query_offset","hits","route_ms"]):
        np.testing.assert_array_equal(d[key],raw["data"][:,j])
    np.testing.assert_array_equal(d["query_offset"],np.arange(NB)%256*4)
    answers=e9["ids"][perm]
    np.testing.assert_array_equal(answers[:,0],answers[:,1])
    np.testing.assert_array_equal(answers[:,0],raw["answers"].reshape(NB,4,10))
    assert (np.diff(np.sort(answers,axis=-1),axis=-1)>0).all()
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    hits=(answers[:,0].reshape(2,1024,10,1)==gt[None,:,None,:]).any(-1).reshape(512,-1).sum(1)
    np.testing.assert_array_equal(hits,d["hits"])
    assert hits.sum()>=.95*NB*40
    toc=dict(np.load(SP/"directory.npz"))
    ro=toc["record_offsets"].astype("i8")
    real_ids=np.fromfile(SP/"posting_ids.i32","<i4")
    slot=slot_map(real_ids,ro)
    replica=np.cumsum(np.r_[0,(np.diff(ro)+3)//4])
    np.testing.assert_array_equal(replica,aligned["offsets"])
    arrays = {name:[] for name in [*ORDERS,"aligned"]}
    costs,unique_vectors,mins,heavy,channels=[],[],[],[],[]
    for i in range(NB):
        sl=slice(i*4,i*4+4)
        hs=np.unique(raw["selected_heads"][sl][raw["active"][sl]])
        start,end=raw["offsets"][i:i+2]
        np.testing.assert_array_equal(hs,raw["page_lists"][start:end])
        ids=np.concatenate([real_ids[ro[h]:ro[h+1]] for h in hs])
        distinct=np.unique(ids)
        unique_vectors.append(len(distinct))
        a=np.unique(slot[distinct]//4).astype("<i4")
        assert len(a)==d["tuple_pages"][i] and hashlib.sha256(a).hexdigest()==e9["page_sha256"][perm[i]]
        bank,minimum,peak,count=reorder(a)
        mins.append(minimum)
        heavy.append(peak)
        channels.append(count)
        copies=np.concatenate([np.arange(replica[h],replica[h+1],dtype="<i4") for h in hs])
        assert len(copies)==d["old_pages"][i]==aligned["pages"][i]
        for name,v in zip(arrays,(a,bank,copies)):
            arrays[name].append(v)
        costs.append(CFG["bank_setup_us"]/1000+
                    (len(a)*CFG["bank_passes"]+20000)/CFG["bank_items_per_ns"]/1e6)
    offsets=np.cumsum(np.r_[0,d["tuple_pages"].astype("i8")])
    aligned_offsets=np.cumsum(np.r_[0,d["old_pages"].astype("i8")])
    pages={k:np.concatenate(v) for k,v in arrays.items()}
    np.savez(out/"pages.npz",**pages,offsets=offsets,aligned_offsets=aligned_offsets)
    payload = dict(trace_index=np.arange(NB),depths=QD,orders=ORDERS,
        route_ms=d["route_ms"],issue_ms=d["issue_ms"],score_ms=d["indirect_ms"],aligned_score_ms=d["old_ms"],
        bank_cost_ms=costs,lower_ms=mins,peak_bank=heavy,peak_channel=channels,
        pages=np.diff(offsets),aligned_pages=np.diff(aligned_offsets),useful_bytes=np.array(unique_vectors)*1024,
        hits=hits,peak_bytes=d["peak_bytes"])
    payload={k:np.asarray(v) for k,v in payload.items()}
    print("matched E009 sha, IDs, GT, routes and all 512 ordered page digests",flush=True)
    return pages,offsets,aligned_offsets,payload


def check_schedule(r,pre,post,w):
    times=np.column_stack([r[k] for k in COLS])
    assert np.min(np.diff(times,axis=1))>=-1e-8
    done=times[:,6].reshape(2,-1)
    np.testing.assert_allclose(times[:,0].reshape(2,-1)[:,:w],0,atol=1e-9)
    if w<256:
        np.testing.assert_allclose(times[:,0].reshape(2,-1)[:,w:],done[:,:-w],atol=1e-9)
    np.testing.assert_allclose(times[:,2]-times[:,1],pre,rtol=0,atol=1./CLOCK)
    np.testing.assert_allclose(times[:,6]-times[:,5],post,rtol=0,atol=1./CLOCK)
    total_busy=0.
    for p in range(2):
        x=times[p*256:(p+1)*256]
        gpu=np.r_[x[:,1:3],x[:,5:7]]
        gpu=gpu[np.lexsort((gpu[:,1],gpu[:,0]))]
        assert np.all(gpu[1:,0]>=gpu[:-1,1]-1e-9)
        last=0.
        for first,end in x[:,3:5]:
            total_busy+=max(0.,end-max(first,last))
            last=max(last,end)
    assert abs(total_busy-r["busy_ms"])<1e-7
    assert r["elapsed_ms"]+1e-7>=r["busy_ms"]
    return times


def phases(s,name,w,extra_us):
    pre=s["route_ms"].copy()
    post=s["aligned_score_ms"] if name=="aligned" else s["score_ms"]
    if name!="aligned":
        pre+=s["issue_ms"]
    if name=="bank":
        pre+=s["bank_cost_ms"]
    if w>1:
        pre+=extra_us/1000
    return pre,post


def main(out):
    sources(out)
    pages,off,ao,s=reconstruct(out)
    engine=build_engine()
    names=[*ORDERS,"aligned"]
    tick=np.zeros(NB)
    solo=np.zeros((NB,3,3))
    for i,name in enumerate(names):
        for k,q in enumerate(QD):
            data=rolling(tick,tick,pages[name],ao if name=="aligned" else off,q,1,engine=engine)
            check_schedule(data,tick,tick,1)
            solo[:,i,k]=data["wait_ms"]
            print("W1",name,q,round(data["busy_ms"],3),flush=True)
    legacy=np.load(E4/"layout.npz")
    aligned=np.load(E9/"raw/aligned.npz")
    np.testing.assert_array_equal(legacy["depths"],QD)
    np.testing.assert_array_equal(aligned["depths"],QD)
    np.testing.assert_allclose(solo[:,0],legacy["wait_ms"][:,3],atol=1e-9,rtol=0)
    np.testing.assert_allclose(solo[:,2],aligned["wait_ms"],atol=1e-9,rtol=0)
    assert (solo[:,:2]+1e-9>=s["lower_ms"][:,None,:]).all()
    s.update(wait_ms=solo[:,:2],aligned_wait_ms=solo[:,2])
    np.savez_compressed(out/"service.npz",**s)
    print("matched E004/E009 W1 3072 barriers across all QDs; service.npz ready",flush=True)
    # W1 and serialized media are exact recurrences given independent service.
    # Shared-credit schedules and the all-addresses benchmark use global events.
    log=[]
    ref=[]
    for i,name in enumerate(names):
        for k,q in enumerate(QD):
            for w in [2,4,256]:
                pre,post=(tick,tick) if w==256 else phases(s,name,w,CFG["window_control_us"])
                timed=rolling(pre,post,pages[name],ao if name=="aligned" else off,q,w,engine=engine)
                stamp=check_schedule(timed,pre,post,w)
                assert timed["max_qd"]==q and timed["max_media_batches"]<=w
                if w!=256:
                    serial=replay(pre,post,solo[:,i,k],w)
                    # Non-overlapping media spans imply identical closed-loop timing.
                    if timed["max_media_batches"]==1:
                        np.testing.assert_allclose(stamp,np.column_stack([serial[j] for j in COLS]),atol=.001,rtol=0)
                log.append([i,q,w,timed["busy_ms"],timed["max_qd"],timed["max_media_batches"],timed["completed_pages"]])
                ref.append(stamp)
                print("shared",name,q,w,round(timed["busy_ms"],3),round(timed["elapsed_ms"],3),flush=True)
    np.savez_compressed(out/"shared.npz",names=names,columns=COLS,grid=log,times_ms=ref,
        fields=["order_idx","qd","window","busy_ms","max_qd","max_media_batches","completed_pages"])
    print("complete, 27 shared-controller or oracle timeline cases, no GPU execution",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
