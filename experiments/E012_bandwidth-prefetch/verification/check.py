"""Independent E012 check. Uses only archived traces, Python heapq and NumPy."""
from pathlib import Path
from heapq import heappush, heappop
import hashlib
import csv
import json
import numpy as np

EXP=Path("experiments/E012_bandwidth-prefetch")
R=EXP/"results/replay-001"
D=R/"raw"
fixed=Path("experiments/E009_aligned-replica/results/paired-001/raw")
SP=Path("build/tier30/spann")
tick=3000000
Q=(512,4096,20000)
ORDERS=("ascending","bank","aligned")


def eq(a,b,eps=1.e-8):
    np.testing.assert_allclose(a,b,atol=eps,rtol=0)


def load(path):
    with np.load(path) as f:
        return dict(f)


def table(f):
    with (EXP/"analysis"/f).open() as src:
        return list(csv.DictReader(src))


def provenance():
    record=json.loads((R/"run.json").read_text())
    assert record["status"]=="completed" and record["exit_code"]==0 and record["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
    n=0
    for block in (record["source_versions"]["sha256"],record["raw_sha256"],json.loads((D/"inputs.json").read_text())):
        for path,h in block.items():
            with Path(path).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==h,path
            n+=1
    print("Provenance digests",n,flush=True)


def pages_and_payload(a,z):
    raw=load(fixed/"batches.npz")
    perm=np.argsort(raw["data"][:,0])
    rec=dict(zip(raw["columns"],raw["data"][perm].T))
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    out=raw["ids"][perm]
    np.testing.assert_array_equal(out[:,0],out[:,1])
    truth=np.tile(gt,(2,1)).reshape(512,4,10)
    hits=(out[:,0,:,:,None]==truth[:,:,None,:]).any(axis=-1).sum((1,2))
    assert hits.sum()==19470 and np.array_equal(hits,z["hits"])
    for name,target in (("issue_ms","issue_ms"),("indirect_ms","score_ms"),("old_ms","aligned_score_ms"),
                        ("route_ms","route_ms"),("peak_bytes","peak_bytes"),("tuple_pages","pages"),("old_pages","aligned_pages")):
        assert np.array_equal(rec[name],z[target])
    orig=load(Path("experiments/E004_single-copy-layout/results/layout-001/raw/layout.npz"))
    rep=load(fixed/"aligned.npz")
    eq(orig["wait_ms"][:,3],z["wait_ms"][:,0])
    eq(rep["wait_ms"],z["aligned_wait_ms"])
    np.testing.assert_array_equal(np.diff(a["offsets"]),z["pages"])
    np.testing.assert_array_equal(np.diff(a["aligned_offsets"]),z["aligned_pages"])
    ids=np.memmap(SP/"posting_ids.i32",mode="r",dtype="<i4")
    offs=load(SP/"directory.npz")["record_offsets"]
    routes=load(SP/"staged/p35.npz")
    np.testing.assert_array_equal(out[:,0].reshape(-1,10),routes["answers"])
    for i in range(512):
        start,end=a["offsets"][i:i+2]
        p=a["ascending"][start:end]
        b=a["bank"][start:end]
        assert hashlib.sha256(p).hexdigest()==raw["page_sha256"][perm[i]]
        assert np.array_equal(np.sort(b),p) and np.all(np.diff(p)>0)
        lists=routes["page_lists"][slice(*routes["offsets"][i:i+2])]
        selected=np.concatenate([ids[offs[h]:offs[h+1]] for h in lists])
        assert z["useful_bytes"][i]==np.unique(selected).size*1024
        ref=np.concatenate([np.arange(rep["offsets"][h],rep["offsets"][h+1]) for h in lists])
        np.testing.assert_array_equal(a["aligned"][slice(*a["aligned_offsets"][i:i+2])],ref)
        bank_count=np.bincount(p%20000,minlength=20000)
        assert bank_count.max()==z["peak_bank"][i]
        threshold=max(j*60000+64*(np.clip(bank_count-(j-1),0,None).reshape(-1,16).sum(0)).max()
                      for j in range(1,bank_count.max()+1))
        floor=[max(threshold,60064*((len(p)+q-1)//q))/tick for q in Q]
        eq(floor,z["lower_ms"][i])
        if i%64==0:
            stacks={}
            for page in map(int,p):
                stacks.setdefault(page%20000,[]).append(page)
            order=sorted(stacks,key=lambda k:(-len(stacks[k]),k))
            layers=[stacks[key][layer] for layer in range(int(bank_count.max()))
                    for key in order if len(stacks[key])>layer]
            np.testing.assert_array_equal(layers,b)
    eq(z["bank_cost_ms"],.002+(z["pages"]*2+20000)/16e6)
    print("512 routing digests, 3,072 W1 waits, 512 masks/bytes/floors and 8 explicit layered orders matched",flush=True)


def heap_compare(stream,off,pub,qd,stop=4):
    # Given independently checked GPU publish times, issue the next FIFO page
    # when that publication and a credit are both available. Reserve future bank
    # slots in FIFO order; use a binary heap to serialize senses and link returns.
    bank=[0]*20000
    channels=[0]*16
    n=len(pub)
    first=[None]*n
    last=[None]*n
    outstanding=np.diff(off).tolist()
    i=0
    start=int(off[0])
    ends=off[1:].tolist()
    heap=[]
    # At most 20,000 credits are active, but many later batches can overlap the
    # end of the last scored batch. Feed subsequent pages until all first four drain.
    fed=0
    left=stop
    def push(credit):
        nonlocal fed,i
        if i==n:
            return
        t=max(credit,pub[i])
        if first[i] is None:
            first[i]=t
        page=int(stream[start+fed])
        k=page%20000
        bank[k]=max(t,bank[k])+60000
        heappush(heap,(bank[k],page%16,i))
        fed+=1
        if start+fed==ends[i]:
            i+=1
    for _ in range(qd):
        push(0)
    while left:
        t,ch,j=heappop(heap)
        if ch<16:
            channels[ch]=max(t,channels[ch])+64
            heappush(heap,(channels[ch],16,j))
        else:
            outstanding[j]-=1
            if not outstanding[j]:
                last[j]=t
                if j<stop:
                    left-=1
            push(t)
    return np.column_stack([first[:stop],last[:stop]]),fed


def phases(z,name,fee,bankcost):
    pre=z["route_ms"]+float(fee)/1000
    if name!="aligned":
        pre=pre+z["issue_ms"]
    if bankcost:
        pre=pre+z["bank_cost_ms"]
    return pre,z["aligned_score_ms"] if name=="aligned" else z["score_ms"]


def cpu_line(pre,post,w,delivered=None,delay=None):
    # Single producer/consumer GPU reconstructed from service times. Isolated
    # media uses service times directly, shared media supplies completion events.
    n=len(pre)
    line=np.zeros((n,7),dtype=np.int64 if delivered is not None else float)
    emitted=retired=0
    clock=0
    while retired<n:
        if retired<emitted and (line[retired,4]<=clock or emitted==min(retired+w,n)):
            clock=max(clock,line[retired,4])
            line[retired,5]=clock
            clock+=post[retired]
            line[retired,6]=clock
            retired+=1
        else:
            j=emitted
            assert j<min(n,retired+w)
            line[j,0]=line[j-w,6] if j>=w else 0
            line[j,1]=clock
            clock+=pre[j]
            line[j,2]=clock
            if delivered is not None:
                line[j,4]=delivered[j]
            else:
                line[j,3]=max(clock,line[j-1,4] if j else 0)
                line[j,4]=line[j,3]+delay[j]
            emitted+=1
    return line


def timeline(a,z,x):
    ref={}
    tested=0
    pages_fed=0
    for row,t in zip(x["grid"],x["times_ms"]):
        pos,q,w=map(int,row[:3])
        name=ORDERS[pos]
        off=a["aligned_offsets" if pos==2 else "offsets"]
        assert row[4]==q and row[6]==off[-1]
        pre,post=phases(z,name,10,pos==1)
        if w==256:
            pre=post=np.zeros(512)
        t0=np.rint(t*tick).astype('i8')
        assert (np.diff(t0,axis=1)>=0).all()
        busy=0
        overlap=0
        for first in (0,256):
            stop=first+256
            chunk=t0[first:stop]
            estimated=cpu_line(np.rint(pre[first:stop]*tick).astype("i8"),
                               np.rint(post[first:stop]*tick).astype("i8"),w,delivered=chunk[:,4])
            np.testing.assert_array_equal(chunk[:,[0,1,2,4,5,6]],estimated[:,[0,1,2,4,5,6]])
            events=sorted([(start,1) for start in chunk[:,3]]+[(end,-1) for end in chunk[:,4]])
            active=prev=0
            for now,k in events:
                if active:
                    busy+=now-prev
                prev=now
                active+=k
                overlap=max(overlap,active)
            # Both passes on headline. First pass for the remainder, including
            # W2/W4 at QD 512 plus all oracle and bank-order variants.
            if first==0 or (pos==0 and q==20000 and w==2):
                exact,fed=heap_compare(a[name],off[first:stop+1],chunk[:,2].tolist(),q)
                np.testing.assert_array_equal(exact,chunk[:len(exact),3:5])
                tested+=len(exact)
                pages_fed+=fed
        eq(busy/tick,row[3])
        assert overlap==row[5]
        assert (name,q,w) not in ref
        ref[name,q,w]=t
    assert len(ref)==27
    for name in ORDERS:
        for q in Q:
            k=Q.index(q)
            delay=z["aligned_wait_ms"][:,k] if name=="aligned" else z["wait_ms"][:,ORDERS.index(name),k]
            off=a["aligned_offsets" if name=="aligned" else "offsets"]
            ix=int(off[1])
            exact,fed=heap_compare(a[name],off[:2],[0],q,stop=1)
            eq(exact[0,1]/tick,delay[0])
            pages_fed+=fed
    print("27 global GPU schedules and media unions matched. Independent heap completed",tested+9,
          "sample barriers with",pages_fed,"pages issued including overlapping next batches.",flush=True)
    return ref


def metrics(z,ref):
    totals={}
    policies=table("policies.csv")
    core=table("headline.csv")
    assert len(core)==27 and len(policies)==84
    assert [r for r in policies if r["controller"] in ("isolated","shared")]==core
    for r in policies:
        name=r["order"]
        w=int(r["window"])
        q=int(r["qd"])
        kind=r["controller"]
        cost=r["window_control_us"]
        k=Q.index(q)
        pre,post=phases(z,name,cost,name=="bank" and kind!="free_reorder")
        if kind=="shared":
            t=ref[name,q,w]
            busy=0.
            for repeat in t.reshape(2,256,7):
                prev=0.
                for start,end in repeat[:,3:5]:
                    busy+=max(0,end-max(start,prev))
                    prev=max(end,prev)
        else:
            delay=z["aligned_wait_ms"][:,k] if name=="aligned" else z["wait_ms"][:,ORDERS.index(name),k]
            t=np.vstack([cpu_line(pre[i:i+256],post[i:i+256],w,delay=delay[i:i+256]) for i in (0,256)])
            busy=delay.sum()
        total=t[255,6]+t[511,6]
        lat=t[:,6]-t[:,0]
        n=z["aligned_pages" if name=="aligned" else "pages"]
        physical=n.sum()*4096/1e6
        useful=z["useful_bytes"].sum()/1e6
        gpu=(pre+post).sum()
        extra=n.max()*4096+2**22+int(name!="aligned")*60_000_000
        bank=int(name=="bank")*w*(8*n.max()+320000)
        vram=(z["peak_bytes"].max()+extra*(w-1)+bank)/2**30
        assert vram<=7
        for f,v in dict(qps=2048000/total,qps_pass1=1024000/t[255,6],qps_pass2=1024000/t[511,6],
                        mean_latency_ms=lat.mean(),p99_ms=np.quantile(lat,.99),pages_per_query=n.mean()/4,
                        useful_fraction=useful/physical,hbf_busy_GBs=physical/busy,hbf_useful_busy_GBs=useful/busy,
                        hbf_busy_fraction=busy/total,e2e_GBs=physical/total,e2e_useful_GBs=useful/total,
                        gpu_control_us=gpu*1000/512,exposed_idle_us=max(0.,(total-gpu)*1000/512),
                        wall_ms=total,busy_ms=busy,vram_gib_est=vram,recall=19470/20480).items():
            eq(float(r[f]),v)
        if kind in ("isolated","shared"):
            totals[name,q,w]=(2048000/total,np.quantile(lat,.99),vram)
    for r in table("oracle.csv"):
        q=int(r["qd"])
        name=r["order"]
        t=ref[name,q,256]
        elapsed=t[255,6]+t[511,6]
        assert np.all(t[:,2]==0)
        n=z["aligned_pages" if name=="aligned" else "pages"]
        eq(float(r["physical_GBs"]),n.sum()*4096/1e6/elapsed)
        eq(float(r["useful_GBs"]),z["useful_bytes"].sum()/1e6/elapsed)
    for r in table("bounds.csv"):
        q=int(r["qd"])
        k=Q.index(q)
        w1,p1,_=totals["ascending",q,1]
        w2,p2,m2=totals["ascending",q,2]
        base=z["wait_ms"][:,0,k]
        eq(float(r["pipeline_qps_ratio"]),w2/w1)
        eq(float(r["pipeline_p99_ratio"]),p2/p1)
        eq(float(r["bank_break_even_us"]),(base-z["wait_ms"][:,1,k]).mean()*1e3)
        eq(float(r["max_savable_us"]),(base-z["lower_ms"][:,k]).mean()*1e3)
        print(q,"W1/W2",w1,w2,"ratio",w2/w1,"P99",p1,p2,"GiB",m2)
        if q==20000:
            assert w2/w1>1.1 and m2<=7
    print("27 headline results, 84 policies, 9 controller-only rows and 3 bounds checked.")


if __name__=="__main__":
    provenance()
    a=load(D/"pages.npz")
    z=load(D/"service.npz")
    x=load(D/"shared.npz")
    pages_and_payload(a,z)
    ref=timeline(a,z,x)
    metrics(z,ref)
