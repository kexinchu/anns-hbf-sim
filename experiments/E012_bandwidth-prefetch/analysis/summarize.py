"""Aggregate E012 timelines. Additional sensitivity rows reuse isolated barriers."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
D=Path("experiments/E012_bandwidth-prefetch")
sys.path.insert(0,str(D/"code"))
from pipeline import replay, COLS
from replay import CFG, phases, check_schedule, QD
raw=D/"results/replay-001/raw"
s=dict(np.load(raw/"service.npz"))
sim=dict(np.load(raw/"shared.npz"))
assert sim["columns"].tolist()==list(COLS)
assert sim["names"].tolist()==["ascending","bank","aligned"]
assert np.all(s["trace_index"]==np.arange(512))
assert s["hits"].sum()==19470
bytes_used=s["useful_bytes"].sum()
duty=CFG["window_control_us"]
out=[]
oracles=[]
bounds=[]

def csvout(path,rows):
    with (D/"analysis"/path).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def workspace(order,w):
    n=int(s["aligned_pages" if order=="aligned" else "pages"].max())
    extra=n*4096+CFG["per_extra_slot_metadata_bytes"]
    if order!="aligned":
        extra+=2*7_500_000*4 # two full int32 vectors for sorted page IDs and inverse page-slot map
    # Count a scratch reservation per bank-aware slot, even if an external controller owns it.
    reserve=w*(8*n+20000*16) if order=="bank" else 0
    return (s["peak_bytes"].max()+extra*(w-1)+reserve)/2**30

def metrics(order,q,w,mode,extra,bank,pre,post,stamp,busy,distinct):
    n=512
    pages=s["aligned_pages" if order=="aligned" else "pages"]
    traffic=pages.sum()*4096
    end=stamp[255::256,6]
    wall=end.sum()
    response=stamp[:,6]-stamp[:,0]
    task=stamp[:,6]-stamp[:,1]
    queue=stamp[:,1]-stamp[:,0]
    hbf=stamp[:,4]-stamp[:,2]
    active=pre.sum()+post.sum()
    capacity=min(3072,q*4096/(20000+64/3))
    assert 0<=wall-active+1e-3 and busy<=wall+1e-3 and traffic/busy/1e6<=capacity+.001
    assert workspace(order,w)<=7
    return dict(order=order,qd=q,window=w,controller=mode,window_control_us=extra,bank_cost_us=bank,
        qps=n*4000/wall,qps_pass1=1024000/end[0],qps_pass2=1024000/end[1],
        mean_latency_ms=response.mean(),p99_ms=np.percentile(response,99),
        p99_after_start_ms=np.percentile(task,99),admission_queue_us=queue.mean()*1000,
        pages_per_query=pages.mean()/4,physical_MB_q=traffic/2048/1e6,useful_MB_q=bytes_used/2048/1e6,
        useful_fraction=bytes_used/traffic,hbf_busy_GBs=traffic/busy/1e6,hbf_useful_busy_GBs=bytes_used/busy/1e6,
        hbf_busy_fraction=busy/wall,e2e_GBs=traffic/wall/1e6,e2e_useful_GBs=bytes_used/wall/1e6,
        gpu_control_us=active/n*1000,exposed_idle_us=max(0.,(wall-active)/n*1000),publish_to_media_end_us=hbf.mean()*1000,
        max_media_batches=distinct,wall_ms=wall,busy_ms=busy,vram_gib_est=workspace(order,w),
        gpu_only_ceiling_qps=n*4000/active,controller_ceiling_GBs=capacity,
        joint_ceiling_qps=min(capacity*1e9/traffic*2048,n*4000/active),recall=s["hits"].mean()/40)

def unpack(i,q,w):
    k,=np.flatnonzero((sim["grid"][:,:3]==[i,q,w]).all(1))
    grid=dict(zip(sim["fields"],sim["grid"][k]))
    assert grid["max_qd"]==q and grid["max_media_batches"]<=w
    return sim["times_ms"][k],grid

for i,order in enumerate(sim["names"].tolist()):
    for k,q in enumerate(QD):
        wait=s["aligned_wait_ms"][:,k] if i==2 else s["wait_ms"][:,i,k]
        fee=s["bank_cost_ms"].mean()*1000 if i==1 else 0.
        pre,post=phases(s,order,1,0)
        serial=replay(pre,post,wait,1)
        stamp=check_schedule(serial,pre,post,1)
        out.append(metrics(order,q,1,"isolated",0,fee,pre,post,stamp,serial["busy_ms"],1))
        if i==1:
            pre0,post0=phases(s,"ascending",1,0)
            free=replay(pre0,post0,wait,1)
            stamp=check_schedule(free,pre0,post0,1)
            out.append(metrics(order,q,1,"free_reorder",0,0.,pre0,post0,stamp,free["busy_ms"],1))
        for w in [2,4]:
            a,b=phases(s,order,w,duty)
            stamp,grid=unpack(i,q,w)
            assert grid["completed_pages"]==s["aligned_pages" if i==2 else "pages"].sum()
            out.append(metrics(order,q,w,"shared",duty,fee,a,b,stamp,grid["busy_ms"],int(grid["max_media_batches"])))
            for extra in CFG["window_sensitivity_us"]:
                p,z=phases(s,order,w,extra)
                rec=replay(p,z,wait,w)
                stamp=check_schedule(rec,p,z,w)
                out.append(metrics(order,q,w,"exclusive",extra,fee,p,z,stamp,rec["busy_ms"],1))
        stamps,c=unpack(i,q,256)
        t=c["busy_ms"]
        assert np.all(stamps[:,2]==0)
        assert abs(t-stamps[255::256,6].sum())<1e-7
        cap=min(3072,q*4096/(20000+64/3))
        traffic=c["completed_pages"]*4096
        oracles.append(dict(order=order,qd=q,physical_GBs=traffic/t/1e6,useful_GBs=bytes_used/t/1e6,
            ceiling_GBs=cap,ceiling_fraction=traffic/t/1e6/cap,max_media_batches=int(c["max_media_batches"])))

def row(order,q,w,mode=None,extra=None):
    condition=mode or ("shared" if w>1 else "isolated")
    subset=[r for r in out if r["order"]==order and r["qd"]==q and r["window"]==w and
            r["controller"]==condition and (extra is None or r["window_control_us"]==extra)]
    assert len(subset)==1
    return subset[0]

for k,q in enumerate(QD):
    main=row("ascending",q,1)
    two=row("ascending",q,2)
    stack=row("ascending",q,2,"exclusive",duty)
    bank=row("bank",q,1)
    placebo=row("bank",q,1,"free_reorder")
    media=s["wait_ms"][:,0,k]
    alt=s["wait_ms"][:,1,k]
    lower=s["lower_ms"][:,k]
    # Even if GPU and HBF overlap completely, serialized GPU stages limit W2.
    warm=s["route_ms"]+s["issue_ms"]+s["score_ms"]
    bounds.append(dict(qd=q,base_wait_us=media.mean()*1000,bank_wait_us=alt.mean()*1000,
        required_wait_us=lower.mean()*1000,max_savable_us=(media-lower).mean()*1000,
        wins=int(np.sum(alt<media-1e-9)),ties=int(np.sum(np.abs(alt-media)<1e-9)),
        bank_break_even_us=(media-alt).mean()*1000,bank_cost_us=bank["bank_cost_us"],
        bank_qps_ratio=bank["qps"]/main["qps"],free_bank_qps_ratio=placebo["qps"]/main["qps"],
        isolated_ideal_qps=4000/(warm+lower).mean(),isolated_ideal_ratio=(warm+media).mean()/(warm+lower).mean(),
        pipeline_qps_ratio=two["qps"]/main["qps"],pipeline_ratio1=two["qps_pass1"]/main["qps_pass1"],
        pipeline_ratio2=two["qps_pass2"]/main["qps_pass2"],pipeline_p99_ratio=two["p99_ms"]/main["p99_ms"],
        shared_over_exclusive=two["qps"]/stack["qps"],max_control_us_for_gain10=1000*((warm+media).mean()/1.10-warm.mean()),
        w2_vs_aligned_qps=two["qps"]/row("aligned",q,2)["qps"]))
with Path("experiments/E009_aligned-replica/analysis/service.csv").open() as f:
    for original in csv.DictReader(f):
        q=int(original["qd"])
        for alias,name in (("replica","aligned"),("tuple","ascending")):
            baseline=row(name,q,1)
            np.testing.assert_allclose([baseline[k] for k in ["qps","mean_latency_ms","p99_ms"]],
                [float(original[alias+"_"+k]) for k in ["qps","ms","p99"]],rtol=0,atol=1e-8)
csvout("policies.csv",out)
csvout("oracle.csv",oracles)
csvout("bounds.csv",bounds)
headline=[r for r in out if r["controller"] in ("isolated","shared")]
csvout("headline.csv",headline)
print("isolated and shared schedules, then bounds and oracle")
for r in headline:
    print(f"{r['order']:10s} {r['qd']:5d} W{r['window']} {r['qps']:7.2f} QPS "
          f"P99 {r['p99_ms']:6.3f} ms | busy {r['hbf_busy_GBs']:7.2f}, e2e {r['e2e_GBs']:6.2f} "
          f"useful {r['e2e_useful_GBs']:6.2f} GB/s | exposed {r['exposed_idle_us']:7.2f} us")
for name in ("bounds.csv","oracle.csv"):
    print((D/"analysis"/name).read_text())
