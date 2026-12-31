"""T041. Recompute Nsight calibration, GPU projections and closed-loop replay.

Run from repository root with -B. Only the previously verified E016 HBF
service clock and its integer-tick cache are shared with the producer.
"""
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from pathlib import Path
import csv, hashlib, json, math, os, re, sqlite3, sys, tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
E=HERE.parent
OLD=E.parent/"E016_batch-flow/results"
RAW=E/"results/sweep-001/raw"
sys.path.insert(0,str(E/"code"))
tempfile.tempdir=os.environ["TMPDIR"]=str(HERE)
import media_cache

def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def check(a,b,tag=""):
    np.testing.assert_allclose(a,b,atol=2e-8,rtol=3e-10,err_msg=str(tag))

def verify_sources():
    seen={}
    for name in ("profile-001","profile-002","cache-001","sweep-001"):
        j=json.loads((E/"results"/name/"run.json").read_text())
        assert j["exit_code"]==0 and j["status"]=="completed"
        assert j["source_versions"]["git"]=="c58dd196480cca6343c08d92487a59fa3953a584"
        for field in (j["source_versions"]["sha256"],j["dataset"]["sha256"],j["raw_sha256"]):
            for filename,expect in field.items():
                if filename not in seen:
                    with Path(filename).open("rb") as src:
                        seen[filename]=hashlib.file_digest(src,"sha256").hexdigest()
                assert seen[filename]==expect,filename
    print("unique SHA256",len(seen),flush=True)

R=67/(24*128*2*2.37e-3)
S="route1 map1 sq1 route2 map2 sq2 cq score".split()
def calibrate():
    values=defaultdict(list)
    nv={(x["profile"],int(x["rep"]),int(x["b"]),int(x["split"]),x["stage"]):x
        for x in csvrows(RAW/"nvtx.csv")}
    assert len(nv)==924
    for n in (1,2):
        run="profile-00"+str(n)
        loc=E/"results"/run/"raw"
        dev=json.loads((loc/"device.json").read_text())
        assert dev["multiProcessorCount"]==24 and dev["clockRate"]==2370000
        assert dev["memoryClockRate"]*dev["memoryBusWidth"]/4e6==256.032
        cost=np.load(loc/"cost.npz")["data"]
        lengths={(int(x[0]),int(x[2]),int(x[3])):x for x in cost}
        assert len(lengths)==len(cost)==62 and cost[:,18].max()<=7*2**30
        with sqlite3.connect((loc/"gpu.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            kernels=db.execute("""SELECT k.start,k.end,s.value,k.gridX*k.gridY*k.gridZ
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
               UNION ALL SELECT start,end,'__zero',0 FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY 1""").fetchall()
            starts=[t[0] for t in kernels]
            ranges=db.execute("select start,end,text from NVTX_EVENTS where text is not null order by start")
            seen=0
            for a,b,tag in ranges:
                m=re.fullmatch(r'p(\d+)b(\d+)s([01])\.(\w+)',tag)
                if m is None:continue
                rp,size,sp=map(int,m.groups()[:3])
                row=lengths[rp,size,sp]
                stage=m[4]
                span=kernels[bisect_left(starts,a):bisect_left(starts,b)]
                assert span and max(j[1] for j in span)<=b
                # Reduce fully enclosed, individually classified events in ns.
                unit=reduced=score=0.
                names=[]
                for st,en,label,grid in span:
                    d=en-st
                    if label=="__zero":
                        unit+=d
                        reduced+=d/R
                    else:
                        names.append(label)
                        if label=="indirect_top":
                            score+=d
                            continue
                        unit+=d
                        available=1 if label=="ring_doorbell" else max(1.,R*min(1,grid/132)/min(1,grid/24))
                        reduced+=max(min(d,1000),d/available)
                obs=nv.pop((run,rp,size,sp,stage))
                assert names==obs["kernel_names"].split(",") and len(names)==int(obs["kernel_count"])
                assert (score>0)==(stage in ("score","hot"))
                assert int(obs["lo"])==row[1] and int(obs["pages"])==row[13] and int(obs["records"])==row[15]
                cols="other_device_ms scaled_other_ms ns_per_record indirect_ms instrumented_ms".split()
                v=(unit*1e-6,reduced*1e-6,score/row[15])
                check([float(obs[k]) for k in cols],(*v,score*1e-6,(b-a)*1e-6),tag)
                values[size,sp,stage].append(v)
                seen+=1
        assert seen==462
    assert not nv and len(values)==231 and all(len(v)==4 for v in values.values())
    fit={k:np.mean(np.sort(v,axis=0)[1:3],axis=0) for k,v in values.items()}
    saved={(int(x["b"]),int(x["split"]),x["stage"]):
           [float(x[k]) for k in ("other_device_ms","scaled_other_ms","ns_per_record")]
           for x in csvrows(RAW/"fit.csv")}
    assert saved.keys()==fit.keys()
    check(list(fit.values()),[saved[k] for k in fit])
    print("calibration 924 NVTX ranges, 231 medians, R",R,flush=True)
    return fit

def projection(data,fit,mode):
    # Work by shape in vectors. Charge residuals only after accounting for
    # the estimated device spend, and preserve the allocation under clipping.
    q=np.empty((len(data),16))
    for b,s in {tuple(x) for x in data[:,2:4]}:
        ix=np.flatnonzero((data[:,2]==b)&(data[:,3]==s))
        nearest=min((n for n,k,tag in fit if k==s),key=lambda n:(abs(n-b),n))
        f=np.array([fit[nearest,s,k] if s or k[-1]!="2" else [0.,0.,0.] for k in S])
        dur=data[ix,4:12]
        n=data[ix,15]
        cost=np.broadcast_to(f[:,0],dur.shape).copy()
        cost[:,-1]+=n*f[-1,2]*1e-6
        part=np.divide(dur,cost,out=np.ones_like(cost),where=cost>0).clip(max=1)
        resid=np.maximum(dur-cost,0.)*(.5 if mode=="host_half" else 1.)
        gpu=part*f[:,int(mode!="legacy")]
        net=gpu+resid
        cold=n*f[-1,2]*1e-6*part[:,-1]
        hot=n*min(fit[nearest,s,"hot"][2],f[-1,2])*1e-6*part[:,-1]
        mb=n*.001040
        bw=4200 if mode=="slow_hbm" else 4800
        bound=np.maximum(mb,256.032*cold)/bw
        free=np.maximum(bound,hot/R)
        if mode=="compute_only":free=np.maximum(cold/R,mb/bw)
        if mode=="mem_only":free=bound
        if mode=="serial_mix":free=np.maximum(mb/bw,hot/R+(cold-hot)*256.032/bw)
        if mode=="legacy":free=cold
        busy=free if mode in {"no_media","legacy","independent"} else np.maximum(free,mb/(bw-3000))
        q[ix]=np.column_stack((net[:,:3].sum(1),net[:,3:6].sum(1),net[:,6:].sum(1),free,busy,
            resid.sum(1),gpu.sum(1),cold,hot,(part<1).sum(1),mb,net[:,[0,3]].sum(1),
            net[:,[1,2,4,5]].sum(1),net[:,6],net[:,7],resid[:,[0,3]].sum(1)))
    return q

def score_finish(begin,free,slow,intervals):
    # Invert the work integral by solving duration = free + alpha * busy_overlap.
    while intervals and intervals[0][1]<=begin:
        intervals.popleft()
    if free==slow or not intervals or begin+free<=intervals[0][0]:
        return begin+free
    lo,hi=free,slow
    windows=[(max(0,a-begin),b-begin) for a,b in intervals if a<begin+slow]
    alpha=1-free/slow
    for _ in range(47):
        dt=(lo+hi)*.5
        overlap=sum(max(0,min(dt,y)-x) for x,y in windows)
        if dt-alpha*overlap<free:lo=dt
        else:hi=dt
    return begin+(lo+hi)*.5

def simulate(ix,q,media,mode,w,split):
    line=np.zeros((len(ix),12))
    waiting,posts,writes=deque(),deque(),deque()
    gpu=tail=0.
    lag=(60000000+64000)/3e9
    def transfer(j,release,gap_allowed):
        nonlocal tail
        i=ix[j]
        if mode=="no_media":
            line[j,4:6]=line[j,3]
            return
        a=max(tail,release)
        delta=max(line[j,3]-a,0.) if gap_allowed else 0.
        tail=a+media.time(i,delta)
        line[j,4:6]=a,tail
        if delta>=media.A[i]:
            writes.extend(((a+lag,a+media.A[i]),(a+delta+lag,tail)))
            line[j,11]=media.A[i]+media.B[i]
        else:
            writes.append((a+lag,tail))
            line[j,11]=tail-a
    def admit(j):
        if j<len(ix):
            waiting.append(j)
            line[j,0]=gpu
            if mode=="oracle":transfer(j,gpu,False)
    for j in range(w):admit(j)
    while waiting or posts:
        if waiting and (not posts or line[posts[0],5]>gpu):
            k=waiting.popleft()
            posts.append(k)
            z=q[ix[k]]
            line[k,1]=gpu
            gpu+=z[0]+(.010 if w>1 else 0.)
            line[k,2]=gpu
            gpu+=z[1]
            line[k,3]=gpu
            if mode!="oracle":
                early=split and mode!="delay"
                transfer(k,line[k,2] if early else gpu,early)
        else:
            k=posts.popleft()
            a=line[k]
            z=q[ix[k]]
            a[6]=max(gpu,a[5])
            a[8]=a[6]-gpu
            start=a[6]+z[13]
            end=score_finish(start,z[3],z[4],writes)
            a[10]=end-start
            a[9]=max(0.,a[10]-z[3])
            gpu=a[7]=end+z[14]
            admit(k+w)
    assert np.all(line[:,6]>=line[:,5]) and np.all(line[:,1]>=line[:,0])
    assert np.array_equal(line[w:,0],line[:-w,7])
    return line

def metrics(line,rows,parts,w,resident,group):
    finish=line[:,-1,7]
    total=finish.sum()
    size=rows[:,:,2].astype(int)
    assert np.all(size.sum(1)==1024)
    samples=np.array([np.repeat(dt,n) for dt,n in zip(line[:,:,7]-line[:,:,0],size)])
    latency=samples.mean()
    peak=int(rows[:,:,13].max())
    gib=(resident+4096*peak+(w-1)*((4096+28)*peak+30_000_000+2**22))/2**30
    status=("memory+" if gib>7 else "")+("mean" if latency>10 else "")
    status=status.rstrip("+") or "ok"
    batches=size.size
    ctl=.01*int(w>1)*batches
    spend=np.array([parts[:,:,5].sum()+ctl,parts[:,:,6].sum(),parts[:,:,3].sum(),
                    line[:,:,9].sum(),line[:,:,8].sum()])
    assert abs(spend.sum()-total)<1e-6
    z=dict(vram_gib=gib,mean_ms=latency,p99_ms=np.quantile(samples if group=="boundary" else line[:,:,7]-line[:,:,0],.99),
           qps=2_048_000/total,qps0=1_024_000/finish[0],qps1=1_024_000/finish[1],
           mean0=samples[0].mean(),mean1=samples[1].mean(),run0_ms=finish[0],run1_ms=finish[1],
           pages_q=rows[:,:,13].sum()/2048,distinct_q=rows[:,:,21].sum()/2048,
           records_q=rows[:,:,15].sum()/2048,recall=rows[:,:,16].sum()/20480,
           useful_gbs=rows[:,:,21].sum()*.001024/total,wire_gbs=rows[:,:,13].sum()*.004096/total,
           batches=batches,clipped=parts[:,:,9].sum(),exposed_ms=line[:,:,8].mean(),
           contention_ms=line[:,:,9].mean(),front_ms=(parts[:,:,:2].sum()+ctl)/batches,
           route_ms=parts[:,:,11].mean(),route_residual_ms=parts[:,:,15].mean(),
           map_sq_ms=parts[:,:,12].mean(),post_ms=parts[:,:,2].mean(),core_ms=line[:,:,10].mean(),
           media_active_ms=line[:,:,11].mean(),media_pct=line[:,:,11].sum()*100/total)
    z.update(zip("residual_pct other_gpu_pct core_free_pct contention_pct idle_pct".split(),100*spend/total))
    assert z["recall"]==19470/20480
    return status,z,np.quantile(samples,.99)

def replay(fit):
    saved={(x["group"],x["mode"],x["method"],int(x["b"]),int(x["w"])):x
           for x in csvrows(RAW/"policies.csv")}
    modes="main legacy independent no_media oracle delay serial_mix compute_only mem_only slow_hbm host_half".split()
    assert len(saved)==1655
    timelines=np.load(RAW/"timelines.npz")
    tables=np.load(RAW/"projections.npz")
    truth=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    rankings=np.load("build/tier30/spann/staged/p35.npz")["answers"]
    results=[]
    counts=Counter()
    for group,rid,base,ws in [("geometric","gpu-001","flow-001",[1,2,3,4,6,8,12,16]),
                              ("boundary","edge-001","edge-flow-001",[1,2,3])]:
        loc=OLD/rid/"raw"
        z=np.load(loc/"trace.npz")
        data=z["data"]
        media=media_cache.load(loc,E/"results/cache-001/raw")
        budget=int(data[:,18].max()-z["fixed_buffers"].sum())
        assert budget=={"geometric":1053422080,"boundary":1036644864}[group]
        refs={(x["method"],int(x["b"]),int(x["w"])):x
              for x in csvrows(OLD/base/"raw/policies.csv") if x["kind"] in ("bulk","early")}
        groups=defaultdict(lambda:[[],[]])
        cursor=0
        ans=z["answer"]
        for n,row in enumerate(data):
            p,start,b,s=map(int,row[:4])
            nominal=int(row[22]) if group=="boundary" else b
            assert b==min(nominal,1024-start)
            groups[nominal,s][p].append(n)
            query=np.arange(start,start+b)
            answer=ans[cursor:cursor+b]
            assert np.array_equal(answer,rankings[query+1024*p])
            assert (answer[:,:,None]==truth[query,None,:]).any(2).sum()==row[16]
            cursor+=b
        assert cursor==len(ans)
        for (b,s),index in groups.items():
            for v in index:
                v.sort(key=lambda i:data[i,1])
                assert np.array_equal(data[v,1],np.arange(0,1024,b))
        print(group,"resident",budget,"answers",len(ans),"groups",len(groups),flush=True)
        for mode in modes:
            q=projection(data,fit,mode)
            if mode=="main":check(q,tables[group])
            for (b,s),index in groups.items():
                if mode=="delay" and not s:continue
                for w in ws:
                    method="early" if s else ("prefetch" if w>1 else "serial")
                    key=(group,mode,method,b,w)
                    line=np.stack([simulate(ix,q,media,mode,w,s) for ix in index])
                    if mode=="main":
                        check(line,timelines[f"{group}_{method}_b{b}_w{w}"],key)
                    status,m,q99=metrics(line,data[index],q[index],w,budget,group)
                    control=saved.pop(key)
                    assert status==control["status"],key
                    check(list(m.values()),[float(control[k]) for k in m],key)
                    if mode=="legacy":
                        ref=refs.pop((method,b,w))
                        assert status==ref["status"]
                        tags=[k for k in m if k in ref]
                        check([m[k] for k in tags],[float(ref[k]) for k in tags],key)
                    results.append(dict(group=group,mode=mode,method=method,b=b,w=w,status=status,query_p99=q99,**m))
                    counts[mode]+=1
            print(group,mode,counts[mode],flush=True)
        assert not refs
    assert not saved and len(timelines.files)==1+counts["main"]
    return results

def summarize(allrows):
    methods=["serial","prefetch","early"]
    for mode in ("main","legacy","independent","no_media","oracle","host_half","slow_hbm","serial_mix","compute_only","mem_only"):
        selected=[r for r in allrows if r["mode"]==mode]
        print(mode,Counter(r["status"] for r in selected))
        gates=[]
        for group in ("geometric","boundary"):
            for k in (["","0","1"] if mode=="main" else [""]):
                good=[r for r in selected if r["group"]==group and r["vram_gib"]<=7 and r["mean"+(k or "_ms")]<=10]
                winners=[max((r for r in good if r["method"]==m),key=lambda r:r["qps"+k]) for m in methods]
                values=np.array([r["qps"+k] for r in winners])
                print(group,"pass",k or "both",[(r["b"],r["w"],round(float(r["qps"+k]),3)) for r in winners],
                      "gains pct",np.round(100*(values[1:]/values[:-1]-1),4))
                if mode=="main" and not k:
                    gates.append([values[1]>=values[0]*1.10, values[2]>=values[1]*1.05])
                    for r in winners:
                        print(r["method"]," ".join(f"{f}={v:.5f}" for f,v in r.items() if isinstance(v,(int,float))))
        if mode=="main":assert not np.all(gates,axis=0).any()
    for r in allrows:
        if r["group"]=="boundary" and r["mode"]=="main" and r["b"] in (44,48) and r["w"]==2 and r["method"]=="prefetch":
            # Mass conservation diagnostic. The modeled HBM reservation can
            # exceed bytes actually required, including channel/sense tails.
            span=r["media_active_ms"]-.020-64000/3e9
            utilization=r["pages_q"]*2048*4096/(r["batches"]*span*3e9)
            print("boundary",r["b"],"W2",r["status"],r["vram_gib"],r["mean_ms"],r["qps"],"write utilization",utilization)
    print("PASS full rows",len(allrows),flush=True)

if __name__=="__main__":
    verify_sources()
    summarize(replay(calibrate()))
