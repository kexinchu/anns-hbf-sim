"""T049. Rebuild the GPU tariff and check the entire publication/score chronology."""
from baseline import E,IN,OLD,csvrows,verify_path,GIB
from physical import T,inputs,ticks
from collections import defaultdict,Counter
import json,sys,hashlib
import numpy as np

cfg=json.loads((E/"configs/grid.json").read_text())
fixed_order={"ordered","drain_reserve","drain_page","continuous_reserve","continuous_page"}
prev=E.parent/"E017_accelerator-scaling"
weights=np.load(prev/"results/ticks-001/raw/projections.npz")
chunks=np.load(OLD/"results/sim-001/raw/pieces.npz")
raw=lambda x:E/"results"/x/"raw"
def compare(x,row,tag):
    np.testing.assert_allclose(list(x.values()),[float(row[k]) for k in x],atol=1e-8,rtol=5e-11,err_msg=str(tag))
def tick(x):return int(np.floor(float(x)*T+.5))
def setup(b):
    _,d,ix=inputs(b)
    path=IN/("edge-001" if b==48 else "gpu-001")/"raw/trace.npz"
    z=np.load(path)
    g="boundary" if b==48 else "geometric"
    base=int(d[:,18].max()-z["fixed_buffers"].sum())
    assert d[ix,16].sum()==19470 and d[ix,2].sum()==2048
    assert np.array_equal(d[ix,2],np.minimum(b,1024-d[ix,1]))
    return g,d,ix,base,weights[g]
def scaled(ms,grid):
    ratio=max(1.,(67/14.56128)*min(1.,grid/132)/min(1.,grid/24))
    return max(min(ms,.001),ms/ratio)
def calibration():
    info=np.load(raw("gpu-001")/"answers.npz")
    assert int(info["peak"])<=7*GIB
    ans=info["answers"]
    fixed=np.load("build/tier30/spann/staged/p35.npz")["answers"]
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    cases=set()
    cursor=0
    billing=defaultdict(list)
    for r in csvrows(raw("gpu-001")/"dispatch.csv"):
        v={k:(float(z) if k.endswith("_ms") else int(z)) for k,z in r.items()}
        billing[v["B"],v["row"],v["mib"]].append(v)
    sources={b:setup(b)[1:3] for b in cfg["B"]}
    shapes=defaultdict(list)
    ratios=defaultdict(list)
    sample={}
    for B,b,rep,lo,i,m,n,hits in info["cases"]:
        key=B,i,m
        assert key not in cases
        cases.add(key)
        d,ix=sources[B]
        assert i==ix[rep,lo//B] and b==d[i,2] and hits==d[i,16]
        values=ans[cursor:cursor+b]
        assert np.array_equal(values,fixed[rep*1024+lo:rep*1024+lo+b])
        assert (values[:,:,None]==gt[lo:lo+b,None,:]).any(2).sum()==hits
        cursor+=b
        whole=billing[B,i,4096][0]
        items=billing[key]
        assert [a["j"] for a in items]==list(range(n)) and n==(d[i,13]+m*256-1)//(m*256)
        assert sum(a["pages"] for a in items)==d[i,13] and sum(a["records"] for a in items)==d[i,15]
        ratios[B,b,m].append([sum(r[k] for r in items)/whole[k] for k in ("score_ms","hot_ms")])
        for j,x in enumerate(items):
            assert (x["b"],x["rep"],x["lo"],x["chunks"],x["pages"])==(b,rep,lo,n,min(m*256,d[i,13]-m*256*j))
            host=max(0.,x["wall_ms"]-sum(x[k] for k in ("stamp_ms","pack_ms","scan_ms")))
            mark=scaled(x["stamp_ms"],(x["pages"]+255)//256)
            gather=scaled(x["pack_ms"],d[i,14])
            scan=scaled(x["scan_ms"],1)
            u=dict(host_ms=host,pack_ms=gather,scan_ms=scan,stamp_ms=mark,dispatch_ms=host+mark+gather+scan)
            shapes[B,b,m,j].append(u)
            cold,hot=ratios[B,b,m][-1]
            sample[B,i,m,j]=dict(cold_ratio=cold,hot_ratio=hot,**u)
    assert cursor==len(ans)==28672 and len(cases)==len(billing)==532
    fit={}
    for (B,b,m,j),obs in shapes.items():
        means={k:float(np.median([r[k] for r in obs])) for k in obs[0]}
        growth=max(1.,float(np.median(ratios[B,b,m],axis=0).max()))-1.
        fit[B,b,m,j]=dict(n=len(obs),growth=growth,**means)
    print("calibration",cursor,"answers",len(cases),"pairs",len(sample),"samples",len(fit),"keys",flush=True)
    return fit,sample

def controller_plan(a,ids,b,d,p,slices,grain,mode,fit,cap):
    # Form ready-queue timestamps independently. Ordered groups may be
    # physically complete before earlier groups in this same batch.
    gpu=[]
    fixed=mode in fixed_order or mode=="matched"
    starts={}
    endq={}
    admission={}
    closed=[]
    nper=[]
    for k,i in enumerate(ids):
        x=a[a[:,0]==i]
        a0=x[0]
        v=slices[slices[:,0]==i]
        assert len(x)==len(v) and np.array_equal(x[:,1],np.arange(len(v)))
        assert np.all(x[:,2:6]==a0[2:6]) and a0[5]>=a0[4]>=a0[3]>=a0[2]
        assert x[-1,25]==d[i,13] and x[:,15].sum()==d[i,15] and x[:,14].sum()==d[i,13]
        if mode in fixed_order:assert np.array_equal(x[:,15],v[:,11])
        else:assert np.all(np.diff(x[:,6])>0)
        nr=d[i,2]
        admission[k]=tick(a0[2])
        starts[k]=tick(a0[3]),tick(a0[4])
        prep=v[0,3] if fixed else 0.
        assert abs(starts[k][1]-starts[k][0]-tick(p[i,:2].sum()+.01+prep))<=1
        nper.append(len(x))
        enqueue=0
        for j,row in enumerate(x):
            assert x[j,14]==min(grain,d[i,13]-j*grain)
            assert 0<row[15] and row[24]<=20000 and row[13]<=cap and row[13]>=row[14]
            assert row[25]>=sum(x[:j+1,14]) and row[25]<=d[i,13]
            enqueue=max(enqueue,tick(row[6]))
            gpu.append((enqueue,k,j))
            assert row[6]>=a0[5] and row[7]>=row[6] and row[8]>=row[7] and row[10]>=row[9]
            if fixed:
                dispatch,extra=0.,v[j,16]
            else:
                f=fit[b,nr,grain//256,j]
                dispatch=f["dispatch_ms"]
                if mode=="free_dispatch":dispatch=0.
                if mode=="double_dispatch":dispatch*=2
                if mode=="host20":dispatch+=.020
                extra=p[i,3]*f["growth"]/len(x) if len(x)>1 else 0.
            free=tick(p[i,3]*row[15]/d[i,15]+extra)
            busy=max(free,tick(p[i,4]*row[15]/d[i,15])) if mode!="no_hbm" else free
            expected=[free,busy,tick(prep*(j==0)),tick(dispatch),tick(v[j,13]+v[j,14]),tick(v[j,15]),tick(extra),0]
            assert np.max(np.abs(ticks(row[16:24])-expected))<=1
            assert abs(tick(row[8])-tick(row[7])-tick(v[j,6]+dispatch))<=1
            assert abs(tick(row[10])-tick(row[9])-tick(v[j,9]))<=1
            assert abs(tick(row[9])-tick(row[8])-free-tick(row[12]))<=1
            assert free<=tick(row[9])-tick(row[8])+1<=busy+2
        endq[k]=tick(x[-1,10])
        closed.append(endq[k])
    gpu.sort()
    # Starting with W=2, a completion of any batch opens one new admission.
    assert list(admission.values())==[0,0]+sorted(closed)[:-2]
    wall=launched=0
    for (ready,k,j),row in zip(gpu,a):
        assert (ids[k],j)==(row[0],row[1])
        while launched<len(ids) and admission[launched]<=wall and wall<ready:
            assert starts[launched][0]==wall
            wall=starts[launched][1];launched+=1
        assert tick(row[7])==max(wall,ready)
        assert tick(row[11])==tick(row[7])-wall
        wall=tick(row[10])
    assert launched==len(ids) and wall==max(closed)
    return np.repeat([(endq[k]-admission[k])/T for k in range(len(ids))],d[ids,2])

def verify(name):
    path=raw(name)
    archive=csvrows(path/"grid.csv")
    cfgs={r["ref_key"] for r in archive}
    assert len(cfgs)==len(archive)
    typ=name.split("-")[0]
    if typ=="factor":
        assert cfgs=={f"{v}_{b}_2048_4096" for b in (48,64) for v in fixed_order-{"ordered"}}
    if typ in ("ordered","matched","arrival"):
        assert cfgs=={f"{typ}_{b}_{m}_{c}" for b in (48,64) for m in (128,256,512,1024,1536,2048)
                      for c in (256,512,1024,1536,2048,3072,4096,5120,5888,6144) if c>=m}
    if typ=="refine":
        assert cfgs=={f"{v}_{b}_{m}_{c}" for b in (48,64) for m in (2048,1536) for v in ("arrival","ordered","matched")
                      for c in (2304,2560,2816,3328,3584,3840,4352,4608,4864)}
    fit={}
    if (path/"fit.csv").exists():
        fit,samples=calibration()
        staff=fit.copy()
        for z in csvrows(path/"fit.csv"):
            k=tuple(int(z[j]) for j in ("B","b","mib","j"))
            compare(staff.pop(k),z,k)
        for z in csvrows(path/"samples.csv"):
            k=tuple(int(z[j]) for j in ("B","row","mib","j"))
            compare(samples.pop(k),z,k)
        assert not samples and not staff
    tables=np.load(path/"timelines.npz")
    assert set(tables.files)==cfgs|{s+"_stats" for s in cfgs}|{"columns","stat_names"}
    workload={b:setup(b) for b in cfg["B"]}
    pieces={(g,b,m):chunks[f"{g}_{b}_{m}"] for b,(g,*_) in workload.items() for m in cfg["grain_MiB"]}
    for x in archive:
        key=x["ref_key"]
        b=int(x["b"]);m=int(x["grain_mib"]);cap=int(x["pool_mib"])
        g,d,ix,base,p=workload[b]
        mode=x["mode"];a=tables[key];st=tables[key+"_stats"]
        assert int(x["w"])==2 and m<=cap and key==f"{mode}_{b}_{m}_{cap}"
        lat=[]
        for rep,index in enumerate(ix):
            t=a[np.isin(a[:,0],index)]
            obs=controller_plan(t,index,b,d,p,pieces[g,b,m],m*256,mode,fit,cap*256)
            assert len(obs)==1024
            lat.extend(obs)
            elapsed,active,blocked,starved,full,qd,held,maxqd,received,write=st[rep]
            assert elapsed==t[-1,10] and abs(elapsed-blocked-starved-full)<1e-7
            assert maxqd==20000 and held<=cap*256 and held>=t[:,13].max()
            assert received==d[index,13].sum()==t[:,14].sum()
            assert abs(write-received*4096/T)<1e-10
            assert -1e-9<=full<=active<=elapsed and write<=active+1e-9 and qd<=active*20000+1e-7
            assert abs(elapsed-p[index,:4].sum()-.010*len(index)-t[:,18:24].sum()-t[:,11:13].sum())<1e-6
        resident=base+30_000_000+28*d[ix,13].max()+2**22
        scratch=(28<<20)+cap*1024
        if mode not in fixed_order:scratch+=2*(30_000_000+d[ix,15].max()*4+2**20)
        gib=(resident+scratch+cap*2**20)/GIB
        status="+".join(k for k,v in [("memory",gib>7),("mean",np.mean(lat)>10)] if v) or "ok"
        assert status==x["status"]
        total=st.sum(0);duration=total[0];n=ix.size;pace=1000/n
        summary=dict(vram_gib=gib,resident_bytes=resident,scratch_bytes=scratch,recall=d[ix,16].sum()/20480,
           qps=2_048_000/duration,qps0=1_024_000/st[0,0],qps1=1_024_000/st[1,0],mean_ms=np.mean(lat),
           p99_ms=np.quantile(lat,.99),total_ms=duration,useful_gbs=d[ix,21].sum()*.001024/duration,
           wire_gbs=d[ix,13].sum()*.004096/duration,pages_q=d[ix,13].sum()/2048,records_q=d[ix,15].sum()/2048,
           avg_qd=total[5]/duration,max_qd=st[:,7].max(),peak_used_mib=st[:,6].max()/256,
           saturated_pct=total[4]*100/duration,blocked_pct=total[2]*100/duration,starved_pct=total[3]*100/duration,
           active_pct=total[1]*100/duration,write_pct=total[9]*100/duration,active_wire_gbs=d[ix,13].sum()*.004096/total[1],
           groups_per_batch=len(a)/n,batches=n,base_us=p[ix,:4].sum()*pace+10,
           idle_us=a[:,11].sum()*pace,contention_us=a[:,12].sum()*pace,overhead_us=a[:,18:24].sum()*pace,
           prep_us=a[:,18].sum()*pace,dispatch_us=a[:,19].sum()*pace,list_top_us=a[:,20].sum()*pace,
           release_us=a[:,21].sum()*pace,extra_core_us=a[:,22].sum()*pace,route_sq_us=p[ix,:2].sum()*pace+10,
           cq_return_us=p[ix,2].sum()*pace,score_us=p[ix,3].sum()*pace)
        compare(summary,x,key)
    print(name,"PASS",len(archive),"rows",Counter(x["status"] for x in archive),flush=True)
    for b in (48,64):
        for mode in sorted({x["mode"] for x in archive}):
            feasible=[x for x in archive if int(x["b"])==b and x["status"]=="ok" and x["mode"]==mode]
            if not feasible:continue
            best=max(feasible,key=lambda r:(float(r["qps"]),-int(r["pool_mib"])))
            print(best["ref_key"],"QPS Useful Wire Mean P99 GiB",*[round(float(best[k]),4) for k in ("qps","useful_gbs","wire_gbs","mean_ms","p99_ms","vram_gib")],flush=True)
if __name__=="__main__":
    for name in sys.argv[1:]:verify(name)
