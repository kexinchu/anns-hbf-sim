"""Independent T053 reconstruction, without using the benchmark Python/C++ modules."""
from charge import *
from replay import HZ,ticks
from collections import Counter

def eqt(a,b,epsilon=1):
    delta=np.max(np.abs(ticks(a)-ticks(b)))
    assert delta<=epsilon,(delta,np.shape(a),np.shape(b))
def score_order(admission,start,publish,ready,begin,end,wait):
    # A pending score/finalization always wins over any new admission.
    clock=0.;n=0
    for k in np.argsort(ready,kind="stable"):
        while n<len(admission) and admission[n]<=clock and clock<ready[k]:
            eqt(start[n],clock)
            clock=publish[n]
            n+=1
        eqt(max(clock,ready[k]),begin[k])
        eqt(begin[k]-clock,wait[k])
        clock=end[k]
    assert n==len(admission)
    return clock
def timeline(data,meta,idx,projected,pieces,explicit):
    # Batch-level W2 has two initial entries. The next arrival is the
    # completion of the earliest currently admitted query group.
    if explicit:
        assert np.array_equal(data[:,0],idx)
        assert np.all(np.diff(data[:,1:10],axis=1)>=0)
        admit,front,pub,first,ack,last,scored,merge,done,idle=data[:,1:11].T
        eqt(data[:,14:16],meta[:,4:6])
        eqt(data[:,11],meta[:,6])
        assert np.array_equal(data[:,12:14],meta[:,1:3])
        eqt(done-merge,meta[:,5])
        assert np.all(scored-ack>=data[:,11]-1.e-8)
        wall=score_order(admit,front,pub,scored,merge,done,idle)
    else:
        assert np.array_equal(data[:,0],np.repeat(idx,2))
        assert np.array_equal(data[:,1],np.tile([0,1],len(idx)))
        assert np.array_equal(data[::2,2:6],data[1::2,2:6])
        admit,front,pub,first=data[::2,2:6].T
        done=data[1::2,10]
        ready,start,core,end,release,wait,loss=data[:,6:13].T
        assert np.all(data[:,13]>=data[:,14]) and np.max(data[:,13])<=2**20
        assert np.all(data[:,24]<=20000) and np.array_equal(data[1::2,25],meta[:,1])
        assert np.array_equal(data[:,14],pieces[:,5]) and np.array_equal(data[:,15],pieces[:,11])
        eqt(data[:,16:18],pieces[:,7:9],2)
        eqt(data[:,18:24],np.column_stack((np.repeat(meta[:,7],2)*(data[:,1]==0),np.zeros(len(data)),
             pieces[:,13]+pieces[:,14],pieces[:,15],pieces[:,16],np.repeat(meta[:,8],2)*(data[:,1]==0))))
        eqt(core-start,pieces[:,6]);eqt(release-end,pieces[:,9])
        eqt(end-core-loss,data[:,16])
        assert np.all((end-core)<=data[:,17]+1.e-8) and np.all(loss>=0)
        ready=ready.copy()
        ready[1::2]=np.maximum(ready[1::2],ready[::2])
        wall=score_order(admit,front,pub,ready,start,release,wait)
    eqt(admit,np.r_[0,0,np.sort(done)[:-2]])
    assert np.all(admit<=front) and np.all(first>=pub)
    eqt(pub-front,meta[:,4])
    return done-admit,wall

def check(run):
    directory=E/"results"/run
    raw=directory/"raw"
    m=manifest(directory)
    for file in ("grid.csv","timeline.npz"):verify(m,raw/file)
    x=rows(raw/"grid.csv")
    z=np.load(raw/"timeline.npz")
    keys={r["key"] for r in x}
    assert len(keys)==len(x) and set(z.files)=={"stats","direct","buffered"}|{k+s for s in ("","_inputs","_stat") for k in keys}
    source=json.loads((E/"results/owners-001/raw/summary.json").read_text())
    owners={r["i"]:r for r in source["batches"]}
    ids=np.array(list(owners.keys()))
    db=np.load(D/"gpu-001/raw/trace.npz")
    trace=db["data"]
    pmax=int(trace[ids,13].max())
    base=int(trace[:,18].max()-db["fixed_buffers"].sum()+30_000_000+28*pmax+2**22)
    assert base==1116687300
    L=int(trace[ids,15].sum());U=int(trace[ids,21].sum());P=sum(r["pairs"] for r in owners.values())
    N=int(trace[ids,13].sum())
    assert (N,L,U,P)==(31143678,80870579,68008274,71473003)
    widths={}
    for rep,index in enumerate(ids.reshape(2,16)):
        vector=sum(owners[i]["distinct"] for i in index)
        count=sum(owners[i]["n"] for i in index)
        span=0
        for i in index:
            for mask,n in enumerate(owners[i]["mask_hist"]):
                if mask:
                    bits=[j for j in range(4) if mask>>j&1]
                    span+=n*(bits[-1]+1-bits[0])
        widths[rep]=dict(full=4*count,mask=vector,span=span)
    pc=np.load(PARENT/"E018_streaming-slots/results/sim-001/raw/pieces.npz")["geometric_64_2048"]
    pc=np.vstack([pc[pc[:,0]==i] for i in ids])
    assert np.array_equal(pc[:,0],np.repeat(ids,2))
    projected=np.load(S/"raw/projections.npz")["geometric"]
    v=projected[ids]
    if run.startswith("bounds"):
        assert len(x)==3 and {r["path"] for r in x}=={"full","mask","span"}
        fit={i:{"mask_ms":0.} for i in ids}
        best=0
    else:
        fit,best,_,dev=charges(raw)
        if run.startswith("primary"):
            assert len(x)==31
            direct={(int(r["fifo_mib"]),float(r["sm_fraction"])) for r in x if r["path"]=="direct"}
            assert direct=={(s,j/8) for s in (4,16,32,64) for j in range(2,8)}
            assert {int(r["fifo_mib"]) for r in x if r["path"]=="engine"}=={4,16,32,64}
            assert Counter(r["path"] for r in x)==Counter(direct=24,engine=4,full=1,mask=1,span=1)
        if run.startswith("detail"):assert len(x)==62
    for record in x:
        name=record["key"];path=record["path"];rule=record["policy"]
        fraction=float(record["sm_fraction"]);speed=float(record["score_speed"])
        fifo=int(record["fifo_mib"]);extra=int(record["readout_us"])
        assert name==f"{path}_{rule}_{fifo}_{fraction:g}_{extra}_{speed:g}"
        mode="full" if path.endswith("full") else "span" if path.endswith("span") else "mask"
        isdirect=path not in ("full","mask","span")
        stats=z[name+"_stat"];a=z[name];payload=z[name+"_inputs"]
        planned=[];budget=[]
        for k,i in enumerate(ids):
            work=owners[i];t=fit[i]
            if isdirect:
                engine=path=="engine"
                share=1. if engine or rule=="perfect_share" else 1.-fraction
                setup=t["reset_ms"]+t["owner_ms"]
                if rule=="no_setup":setup=0.
                if rule=="half_setup":setup/=2
                if rule=="fused_owner":setup=t["reset_ms"]
                ahead=setup/share
                merge=t["fence_ms"]+t["merge_ms"]/share
                fdev,tdev=dev[i]
                front=v[k,0]+.010-fdev+fdev/share+ahead
                tail=v[k,2]-tdev+tdev/share+merge
                duration=t["hot_ms"]/speed/(1. if engine else fraction)
                if path in ("landed_free","landed_busy"):
                    duration=max(duration,t["cold_mb"]/(4800 if path=="landed_free" else 1800))
                planned.append([i,work["n"],work["pairs"],trace[i,20],front,tail,duration,ahead,merge,share])
                budget.append([ahead+merge,front+tail-(v[k,0]+.010+v[k,2]),front,tail,duration])
            else:
                pair=pc[2*k:2*k+2]
                extra_mask=0 if rule=="no_setup" or path=="full" else t["mask_ms"]*(2 if rule=="double_setup" else 1)
                front=v[k,0]+.010+pair[0,3]+extra_mask
                bill=extra_mask+pair[0,3]+pair[:,13:17].sum()
                planned.append([i,work["n"],work["records"],trace[i,20],front,v[k,3],v[k,4],pair[0,3],extra_mask,2*(k%16)])
                budget.append([bill,bill,front,pair[:,[6,9]].sum(),pair[:,7].sum()])
        np.testing.assert_allclose(payload,planned,rtol=1.e-12,atol=1.e-12)
        durations=[];lat=[]
        for rep,events in enumerate(np.split(a,2)):
            selected=slice(rep*16,(rep+1)*16)
            obs,ms=timeline(events,payload[selected],ids[selected],v[selected],np.split(pc,2)[rep],isdirect)
            lat.extend(np.repeat(obs,64));durations.append(ms)
            elapsed,active,blocked,dry,full,area,held,qd,n,busy=stats[rep]
            assert abs(ms-elapsed)<1e-8 and abs(ms-blocked-dry-full)<1e-8
            assert n==trace[ids[selected],13].sum() and abs(busy-widths[rep][mode]*1024/HZ)<1.e-8
            assert 0<=full<=active<=ms and busy<=active+1e-9 and 0<area<=active*qd+1.e-6
            assert 0<qd<=20000 and 0<held<=(fifo*1024 if isdirect else 2**20)
        warm=stats.sum(0)
        total=sum(durations)
        wire=sum(w[mode] for w in widths.values())*1024
        served=U*1024
        if not isdirect:
            wr=wire;rd=L*1024
            scratch=(4096+32)*2**20+(0 if path=="full" else 2*pmax*4)
        else:
            wr,rd=(wire,served) if path.startswith("landed_") else (0,0)
            scratch=(fifo+6)*2**20+2*(pmax*36+best*64*10*8)
            # Every useful byte consumes ingress space for at least its sense.
            assert served/total/1e6 <= fifo*2**20/(1000*(20+extra))+1e-8
        memory=(base+scratch)/2**30
        avg=float(np.mean(lat))
        invalid=[k for k,flag in (("memory",memory>7),("mean",avg>10)) if flag]
        assert record["status"]==("+".join(invalid) or "ok")
        ctrl,inc,front,post,score=np.mean(budget,axis=0)*1000
        wait=1000*np.sum(a[:,10 if isdirect else 11])/32
        contention=0 if isdirect else a[:,12].sum()*1000/32
        assert abs(front+post+wait+contention+(0 if isdirect else score)-total*1000/32)<1.e-4
        result=dict(vram_gib=memory,resident_bytes=base,scratch_bytes=scratch,shards=best if isdirect else 0,
                    recall=19470/20480,qps=2048000/total,qps0=1024000/durations[0],qps1=1024000/durations[1],
                    mean_ms=avg,p99_ms=np.quantile(lat,.99),elapsed_ms=total,useful_gbs=served/total/1e6,
                    wire_gbs=wire/total/1e6,wire_MB_q=wire/2048e6,hbm_write_MB_q=wr/2048e6,
                    hbm_read_MB_q=rd/2048e6,hbm_payload_gbs=(wr+rd)/total/1e6,hbm_payload_MB_q=(wr+rd)/2048e6,
                    pages_q=N/2048,pairs_q=(P if isdirect else L)/2048,avg_qd=warm[5]/total,
                    peak_qd=stats[:,7].max(),occupancy_mib=stats[:,6].max()/(1024 if isdirect else 256),
                    blocked_pct=100*warm[2]/total,dry_pct=100*warm[3]/total,full_pct=100*warm[4]/total,
                    hbf_active_pct=100*warm[1]/total,control_us=ctrl,increment_us=inc,front_us=front,post_us=post,
                    score_us=score,contention_us=contention,front_idle_us=wait,score_util_pct=score*32/(10*total),
                    batch_us=total*1000/32)
        compare_dict(result,record,name)
        if path=="full":
            anchor=np.load(PARENT/"E019_continuous-feed/results/factor-001/raw/timelines.npz")
            old="continuous_reserve_64_2048_4096"
            np.testing.assert_array_equal(anchor[old],a)
            np.testing.assert_array_equal(anchor[old+"_stats"],stats)
    print("PASS",run,len(x),"points",Counter(r["status"] for r in x))
    for mode in sorted({v["path"] for v in x}):
        ok=[r for r in x if r["path"]==mode and r["status"]=="ok"]
        if ok:
            winner=max(ok,key=lambda k:float(k["qps"]))
            print(winner["key"],*[round(float(winner[k]),4) for k in ("qps","mean_ms","p99_ms","useful_gbs","wire_gbs")])
PARENT=E.parent
if __name__=="__main__":
    for run in sys.argv[1:]:check(run)
