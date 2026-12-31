"""Independent CPU verifier for E018. Rebuild all active slot traces."""
from t045_common import *
from medium_check import media
from statistics import median
import sys
from types import SimpleNamespace
from collections import Counter
from functools import lru_cache

SIM=raw(sys.argv[1] if len(sys.argv)>1 else "sim-001")
G=67/14.56128
def check(a,b,tag="",atol=2e-5,rtol=5e-7):
    if not np.allclose(a,b,atol=atol,rtol=rtol):
        np.testing.assert_allclose(a,b,atol=atol,rtol=rtol,err_msg=str(tag))

def compare_row(calculated,saved,tag,atol=1e-10,rtol=1e-10):
    check(list(calculated.values()),[float(saved[k]) for k in calculated],(tag,list(calculated)),atol,rtol)

def calibrated():
    rawcost=gpu_cost()
    saved={(int(x["rep"]),int(x["lo"]),int(x["nominal"]),int(x["mib"])):x for x in rows(SIM/"gpu_samples.csv")}
    fitted={(int(x["b"]),int(x["mib"])):x for x in rows(SIM/"gpu_fit.csv")}
    records=defaultdict(list)
    def scaled(t,blocks):
        accel=max(1.,G*min(1.,blocks/132)/min(1.,blocks/24))
        return max(min(t,.001),t/accel)
    for (rep,lo,b,m),cost in rawcost.items():
        ref=rawcost[rep,lo,b,4096]
        assert len(ref)==1
        k=cost[0]["b"]
        assert all(x["chunks"]==len(cost) and x["prep_ms"]==cost[0]["prep_ms"] for x in cost)
        assert sum(x["records"] for x in cost)==ref[0]["records"]
        row=dict(prep=cost[0]["prep_ms"],prep_device=cost[0]["prep_device_ms"],
                 hot_ratio=sum(x["hot_ms"] for x in cost)/ref[0]["hot_ms"],
                 cold_ratio=sum(x["score_ms"] for x in cost)/ref[0]["score_ms"],
                 list_ms=median(scaled(x["list_ms"],x["lists"]) for x in cost),
                 merge_ms=median(scaled(x["merge_ms"],k) for x in cost),
                 release_ms=median(x["release_ms"] for x in cost))
        compare_row(dict(b=k,ns=len(cost),**row),saved.pop((rep,lo,b,m)),"paired samples")
        records[k,m].append(row)
    assert not saved and records.keys()==fitted.keys()
    fit={}
    for index,rs in records.items():
        f={k:float(np.median([r[k] for r in rs])) for k in rs[0]}
        compare_row(dict(n=len(rs),**f),fitted[index],"fitted")
        fit[index]=f
    print("GPU pairs",len(rawcost),"fits",len(fit),"calibrated B",sorted(set(b for b,m in fit)),flush=True)
    return fit

def pricing(rows_in,data,p,medium,counts,fit,g,m,mode):
    weight=0 if m==4096 or mode=="free" else (2 if mode=="double" else 1)
    segments=[]
    tariff=[]
    for batch,i in enumerate(rows_in):
        size,pg,nrec=map(int,data[i,[2,13,15]])
        parts=medium[g,i,m]
        n=len(parts)
        records=counts[i,m].sum(1).tolist() if m!=4096 else [nrec]
        ref=min(b for b,x in fit if x==m and b>=size)
        f=fit[ref,m]
        prep=f["prep"]*weight
        front=p[i,:2].sum()+prep
        penalty=max(0.,f["hot_ratio"]-1,f["cold_ratio"]-1)*p[i,3]*weight/n if n>1 else 0.
        assert len(records)==n and sum(records)==nrec
        for j,((npages,dt,edges,cumulative),r) in enumerate(zip(parts,records)):
            last=j==n-1
            free=(r*p[i,3])/nrec+penalty
            busy=free if mode=="no_hbm" else max(free,r*p[i,4]/nrec)
            cq=npages*p[i,13]/pg
            lists=(not last)*weight*f["list_ms"]
            tops=(not last)*weight*f["merge_ms"]
            fence=weight*f["release_ms"]+.020*(mode=="host20")
            tail=lists+tops+fence+p[i,14]*last
            lease=npages if m==4096 else m*256
            overhead=lists+tops+fence+penalty
            tariff.append([i,j,front,prep,dt,npages,cq,free,busy,tail,lease,r,overhead,lists,tops,fence,penalty])
            segments.append(SimpleNamespace(k=batch,j=j,row=i,first=not j,last=last,
                front=front,dt=dt,pg=npages,lease=lease,cq=cq,records=r,free=free,busy=busy,tail=tail,
                extra=(prep if not j else 0.,lists,tops,fence,penalty),x=edges,y=cumulative))
    return segments,np.array(tariff)

def complete(t,free,busy,segments,start,stop,events):
    # Invert piecewise-linear service exactly using interpolation on work done.
    if free>=busy:return t+free
    loss=1-free/busy
    remain=free
    for k in range(start,stop):
        a,b=events[k,6:8]
        if b<=t:continue
        if a>=t+remain:break
        if t<a:
            remain-=a-t
            t=a
        s=segments[k]
        # Work at segment-local time x equals x minus proportion lost to writes.
        local=t-a
        origin=local-loss*np.interp(local,s.x,s.y)
        target=remain+origin
        bound=s.dt-loss*s.y[-1]
        if target<=bound:
            return a+np.interp(target,s.x-loss*s.y,s.x)
        remain=target-bound
        t=b
    return t+remain

def play(segments,w,pool,private):
    # The stream of all leases is known, but no descriptor can be submitted
    # before its batch front-end is complete. Retire in score order.
    n=segments[-1].k+1
    pre=[s.front+.01*(w>1) for s in segments if s.first]
    epochs=np.zeros((n,3))
    events=np.zeros((len(segments),26))
    private_limit=pool//w if private else pool
    in_use=[0]*n
    submitted=retired=reserved=routed=completed=0
    t=io=0.
    while retired<len(segments):
        while submitted<len(segments):
            s=segments[submitted]
            if s.k>=routed or s.lease+reserved>pool:break
            if in_use[s.k]+s.lease>private_limit:break
            in_use[s.k]+=s.lease
            reserved+=s.lease
            ready=max(t,io)
            launch=epochs[s.k,2]
            e=events[submitted]
            e[:8]=(s.row,s.j,*epochs[s.k],t,ready,ready+s.dt)
            e[13]=max(0.,ready-max(launch,io))
            e[15:]=(reserved,s.pg,s.records,s.lease,s.free,s.busy,*s.extra)
            io=ready+s.dt
            submitted+=1
        if routed<n and routed-completed<w and (submitted==retired or events[retired,7]>t):
            epochs[routed,1:]=t,t+pre[routed]
            t+=pre[routed]
            routed+=1
        else:
            assert retired<submitted
            s=segments[retired]
            e=events[retired]
            begin=max(e[7],t)
            score=begin+s.cq
            finish=complete(score,s.free,s.busy,segments,retired+1,submitted,events)
            e[8:13]=(begin,score,finish,finish+s.tail,begin-t)
            e[14]=max(0.,finish-score-s.free)
            t=finish+s.tail
            reserved-=s.lease
            in_use[s.k]-=s.lease
            assert 0<=reserved<=pool
            if s.last:
                assert completed==s.k
                if completed+w<n:epochs[completed+w,0]=t
                completed+=1
            retired+=1
    assert not reserved and not any(in_use) and completed==routed==n
    return events

def stats(traces,d,ix,p,w):
    # Use the individual query's own start and completion to handle short tails.
    lat=[]
    for t,index in zip(traces,ix):
        first=t[:,1]==0
        end=np.flatnonzero(np.r_[first[1:],True])
        delay=t[end,11]-t[first,2]
        assert np.array_equal(t[first,0],index)
        assert np.all(t[:,5]>=t[:,4]) and np.all(t[1:,6]>=t[:-1,7]-1e-10)
        assert np.all(t[:,8]>=t[:,7]) and np.all(t[:,11]>=t[:,10])
        lat.append(np.repeat(delay,d[index,2]))
    latency=np.array(lat)
    assert latency.shape==(2,1024)
    a=np.vstack(traces)
    n=ix.size
    t0,t1=[x[-1,11] for x in traces]
    elapsed=t0+t1
    qps=2_048_000/elapsed
    issue=a[a[:,1]==0]
    m=dict(qps=qps,mean_ms=latency.mean(),p99_ms=np.quantile(latency,.99),
           qps0=1_024_000/t0,qps1=1_024_000/t1,mean0=latency[0].mean(),mean1=latency[1].mean(),
           total_ms=elapsed,batches=n,queries=2048,slabs_per_batch=len(a)/n,peak_used_mib=a[:,15].max()/256,
           media_ms=(a[:,7]-a[:,6]).sum()/n,front_ms=(issue[:,4]-issue[:,3]).mean(),post_ms=(a[:,11]-a[:,8]).sum()/n,
           idle_ms=a[:,12].sum()/n,stall_ms=a[:,13].sum()/n,contention_ms=a[:,14].sum()/n,overhead_ms=a[:,21:].sum()/n,
           base_ms=p[ix,:4].sum()/n+.01*(w>1),pages_q=d[ix,13].sum()/2048,records_q=d[ix,15].sum()/2048,
           unique_q=d[ix,21].sum()/2048,recall=d[ix,16].sum()/20480)
    m.update(dict(zip("prep_ms list_ms top_ms release_ms extra_core_ms".split(),a[:,21:].sum(0)/n)))
    for k,key in (("service","media"),("idle","idle"),("contention","contention")):
        m[k+"_pct"]=100*n*m[key+"_ms"]/elapsed
    m["useful_gbs"]=m["unique_q"]*1024*qps/1e9
    m["wire_gbs"]=m["pages_q"]*4096*qps/1e9
    assert abs((m["base_ms"]+m["idle_ms"]+m["overhead_ms"]+m["contention_ms"])*n-elapsed)<1e-5
    assert m["recall"]==19470/20480
    return m

def pick(candidates):
    return min(candidates,key=lambda x:(-x["qps"],x["pool_mib"],x["mean_ms"]))

def key(z):return (z["group"],int(z["b"]),int(z["w"]),int(z["mib"]),z["kind"],int(z["slots"]),z["mode"])

def verify():
    provenance([SIM.parent.name])
    fit=calibrated()
    med=media()
    saved={key(x):x for x in rows(SIM/"policies.csv")}
    traces=np.load(SIM/"timelines.npz")
    blocks=np.load(SIM/"pieces.npz")
    proj=np.load(PREV/"results/ticks-001/raw/projections.npz")
    records=[]
    checked=set()
    seen_blocks=set()
    baseline={(x["group"],int(x["b"]),int(x["w"])):x for x in rows(PREV/"analysis/primary.csv") if x["method"]!="early"}
    refdiff=[]
    for g in RUNS:
        d,ix,base=group_data(g)
        p=proj[g]
        logical=work(g)
        for b,ids in ix.items():
            peak=d[ids,13].max()
            for m in MIB:
                main_options=defaultdict(list)
                modes=["main"] if m==4096 else ["main","partitioned","free","double","host20","no_hbm"]
                for mode in modes:
                    rep=[pricing(index,d,p,med,logical,fit,g,m,mode) for index in ids]
                    if mode=="main":
                        label=f"{g}_{b}_{m}"
                        check(np.vstack([bill for a,bill in rep]),blocks[label],label,1e-10,1e-10)
                        seen_blocks.add(label)
                    max_chunks=max(s.j for a,bill in rep for s in a)+1
                    for w in GRID["windows"]:
                        resident=base+(w-1)*(30000000+peak*(4+16+8)+2**22)
                        scratch=0 if m==4096 else w*12*2**20
                        left=(7*GIB-resident-scratch)//2**20
                        choices=sorted(set(GRID["slots"])|{5,left//m,left//m+1})
                        if m==4096:
                            shapes=[("static",w,peak*w),("whole_pool",0,left*256)]
                        elif mode=="main":
                            shapes=[("stream",i,i*m*256) for i in choices if i>0]
                        elif mode=="partitioned":
                            if w!=2:continue
                            shapes=[("stream",i,i*m*256) for i in choices if i>=2 and i*m<=left]
                        else:
                            feasible=[r for r in main_options[w] if r["vram_gib"]<=7]
                            if not feasible:continue
                            good=[r for r in feasible if r["status"]=="ok"]
                            chosen=pick(good or feasible)
                            i=chosen["slots"]
                            shapes=[("stream",i,i*m*256)]
                        cache={}
                        for kind,nslot,cap in shapes:
                            name=(g,b,w,m,kind,nslot,mode)
                            record=saved.pop(name)
                            unique=(kind,min(nslot,max_chunks*w))
                            if unique not in cache:
                                arr=[play(a,w,cap,mode=="partitioned") for a,bill in rep]
                                summary=stats(arr,d,ids,p,w)
                                cache[unique]=summary
                                if mode=="main":
                                    code=record["ref_key"]
                                    check(np.vstack(arr),traces[code],name,5e-6,2e-8)
                                    checked.add(code)
                            vram=(resident+scratch+cap*4096)/GIB
                            cost=dict(vram_gib=vram,resident_bytes=resident,scratch_bytes=scratch,
                                      pool_mib=cap/256,**cache[unique])
                            assert cost["peak_used_mib"]<=cost["pool_mib"]
                            status="+".join([x for f,x in [(vram>7,"memory"),(cost["mean_ms"]>10,"mean")] if f]) or "ok"
                            assert status==record["status"],name
                            compare_row(cost,record,name,5e-6,2e-7)
                            if mode=="main":
                                code=f"{g}_{b}_{w}_{m}_{kind}_{unique[1] if kind=='stream' else kind}"
                                assert record["ref_key"]==code
                            if kind=="static" and (g,b,w) in baseline:
                                old=baseline[g,b,w]
                                assert status==old["status"]
                                assert abs(float(old["vram_gib"])-vram)<1e-12
                                refdiff.append(abs(cost["qps"]/float(old["qps"])-1))
                            row=dict(group=g,b=b,w=w,mib=m,kind=kind,mode=mode,slots=nslot,status=status,**cost)
                            records.append(row)
                            if mode=="main":main_options[w].append(row)
            print(g,b,"cumulative rows",len(records),"trajectories",len(checked),flush=True)
    assert not saved and set(traces.files)==checked|{"columns"} and set(blocks.files)==seen_blocks|{"columns"}
    assert max(refdiff)<.002
    print("PASS",len(records),"rows",len(checked),"main timelines",len(seen_blocks),"workloads",len(refdiff),"E017 static max relative delta",max(refdiff),flush=True)
    return records

def selection(data):
    old=rows(PREV/"analysis/primary.csv")
    folder=E/"analysis"
    primary={key(z):z for z in rows(folder/"primary.csv")}
    main=[r for r in data if r["mode"]=="main"]
    assert set(primary)==set(map(key,main)) and len(primary)==len(main)
    for x in main:
        z=primary[key(x)]
        assert z["status"]==x["status"]
        fields={k:v for k,v in x.items() if not isinstance(v,str)}
        compare_row(fields,z,"primary",5e-6,2e-7)
    print("main",len(main),Counter(x["status"] for x in main))
    print("stream",Counter(x["status"] for x in main if x["kind"]=="stream"))
    controls={key(x):x for x in data}
    eligible=[x for x in main if x["kind"]=="stream" and x["vram_gib"]<=7 and x["mean_ms"]<=10]
    for g,b in (("geometric",64),("boundary",48)):
        before=[x for x in old if x["group"]==g and float(x["vram_gib"])<=7 and float(x["mean_ms"])<=10]
        ref=[max(float(x[k]) for x in before) for k in ("qps","useful_gbs")]
        candidates=[x for x in eligible if x["group"]==g]
        win=pick(candidates)
        assert key(win)==key(next(z for z in rows(folder/"best.csv") if z["group"]==g))
        passed=any(x["qps"]>=1.1*ref[0] and x["useful_gbs"]>=1.1*ref[1] for x in candidates)
        check_gate=next(z for z in rows(folder/"gates.csv") if z["group"]==g)
        compare_row(dict(qps_reference=ref[0],bw_reference=ref[1],qps=win["qps"],bw=win["useful_gbs"]),check_gate,"gates",5e-6,2e-7)
        assert passed and str(passed)==check_gate["H023"]
        targets=[r for r in candidates if r["b"]==b and r["w"]==2]
        assert targets
        peak=pick(targets)
        print(g,"H022",len(targets),"eligible","H023",passed,"QPS/BW gains",np.array([win["qps"],win["useful_gbs"]])/ref-1,
              "B W MiB slots",key(win),"GiB QPS mean p99 useful wire",*[round(float(win[k]),4) for k in ["vram_gib","qps","mean_ms","p99_ms","useful_gbs","wire_gbs"]])
        for r in rows(folder/"targets.csv"):
            if r["group"]!=g:continue
            selection=r["selection"]
            if selection=="highest_qps":chosen=peak
            else:
                goal=.99*peak["qps"] if selection=="min_pool_99pct" else 0.
                chosen=min((x for x in targets if x["qps"]>=goal),key=lambda x:(x["pool_mib"],-x["qps"]))
            assert key(r)==key(chosen)
        for r in rows(folder/"sensitivity.csv"):
            if r["group"]!=g:continue
            chosen=peak if r["point"]=="target" else win
            alt={}
            for tag in ("main","free","double","host20","no_hbm","partitioned"):
                kk=key(chosen)[:-1]+(tag,)
                alt["partitioned_matched" if tag=="partitioned" else tag]=controls[kk]["qps"]
            alt["partitioned_best"]=pick(x for x in data if x["mode"]=="partitioned" and x["group"]==g and x["b"]==chosen["b"] and x["status"]=="ok")["qps"]
            compare_row(alt,r,"sensitivity",5e-6,2e-7)
    for file in ("frontier.csv","by_chunk.csv","by_pool_limit.csv"):
        for r in rows(folder/file):
            g,b,w,m=key(r)[:4]
            pool=[x for x in eligible if x["group"]==g and x["b"]==b and x["w"]==w]
            if file=="by_chunk.csv":pool=[x for x in pool if x["mib"]==m]
            if file=="by_pool_limit.csv":pool=[x for x in pool if x["pool_mib"]<=float(r["limit_mib"])]
            assert key(r)==key(pick(pool)),(file,key(r),key(pick(pool)))
    print("PASS report selections, H022, H023")
if __name__=="__main__":selection(verify())
