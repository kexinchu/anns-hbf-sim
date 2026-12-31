"""T049 independent E018 re-aggregation and fixed-work bandwidth ceilings.

Run at repository root with -B. This verifier only reads an earlier experiment.
Times are ms, GB/s decimal, GiB binary. One output row per paired policy.
"""
from pathlib import Path
from math import ceil
import csv
import hashlib
import json
import sys
import numpy as np

E=Path(__file__).resolve().parents[1]
OLD=E.parent/"E018_streaming-slots"
IN=E.parent/"E016_batch-flow/results"
GIB=2**30
T=2048
D=4096
RX=3000
HBM=4800

def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))
def verify_path(run,path):
    meta=json.loads((run/"run.json").read_text())
    assert meta["status"]=="completed" and meta["exit_code"]==0
    rel=path.resolve().relative_to(E.parents[1])
    with path.open("rb") as fp:assert hashlib.file_digest(fp,"sha256").hexdigest()==meta["raw_sha256"][str(rel)]

def ceilings(g,b,rid):
    folder=IN/rid
    src=folder/"raw/trace.npz"
    verify_path(folder,src)
    z=np.load(src)
    d=z["data"].astype(np.int64)
    ix=d[(d[:,3]==0)&(d[:,22 if g=="boundary" else 2]==b)]
    ix=ix[np.argsort(ix[:,0]*1024+ix[:,1])]
    assert len(ix)==2*ceil(1024/b) and ix[:,16].sum()==19470
    assert ix[:,2].sum()==T
    assert (ix[:,2]==np.minimum(b,1024-ix[:,1])).all()
    wire=int(ix[:,13].sum())*D/T
    useful=int(ix[:,21].sum())*1024/T
    score=float(ix[:,15].sum())*1040/T
    maxn=int(ix[:,13].max())
    root=int(d[:,18].max()-z["fixed_buffers"].sum())
    extra=30_000_000+28*maxn+4*2**20
    link=16*192
    bank_max=20_000*D/(20e-6)/1e9
    qd=20_000*D/(20e-6+D/192e9+D/3e12)/1e9
    min_qd=ceil(RX*1e9*(20e-6+D/192e9+D/3e12)/D)
    assert RX==min(RX,link,bank_max,qd)
    cap=dict(group=g,b=b,wire_bytes_q=wire,useful_bytes_q=useful,score_bytes_q=score,
             useful_pct=100*useful/wire,pages_q=wire/D,peak_pages=maxn,
             min_qd_no_collisions=min_qd,sense_gbs=bank_max,link_gbs=link,receive_gbs=RX,
             receive_qps=RX*1e9/wire,receive_useful_gbs=RX*useful/wire,
             hbm_qps=HBM*1e9/(score+wire),hbm_useful_gbs=HBM*useful/(score+wire),
             hbm_wire_gbs=HBM*wire/(score+wire),base_bytes=root,extra_window_bytes=extra)
    result=[]
    controls=OLD/"results/control-001/raw/control.csv"
    verify_path(controls.parents[1],controls)
    tuned=[x for x in csvrows(controls) if x["group"]==g and x["status"]=="ok"]
    best=min(tuned,key=lambda x:(-float(x["qps"]),int(x["pool_pages"])))
    assert int(best["b"])==b
    for variant in ("stream_4gib","whole_4gib","whole_tuned"):
        segmented=variant=="stream_4gib"
        optimized=variant=="whole_tuned"
        w=int(best["w"]) if optimized else 2
        pool=int(best["pool_pages"]) if optimized else 2**20
        scratch=12*2**20*w if segmented else 0
        resident=root+extra*(w-1)
        footprint=(resident+scratch+D*pool)/GIB
        assert footprint<=7
        prior=OLD/"results"/("sim-001" if segmented else "control-001")
        tn=prior/"raw/timelines.npz"
        verify_path(prior,tn)
        key=f"{g}_{b}_{w}_"+("2048_stream_2" if segmented else ("best" if optimized else "equal"))
        data=np.load(tn)[key]
        a=data[data[:,1]==0]
        e=data[np.r_[data[1:,1]==0,True]]
        assert np.array_equal(d[a[:,0].astype(int)],ix)
        assert np.all(data[:,15]<=pool) and np.all(data[:,6]>=data[:,5])
        assert np.all(data[:,5]>=data[:,4]) and np.all(data[:,8]>=data[:,7])
        assert np.array_equal(np.add.reduceat(data[:,16],np.flatnonzero(data[:,1]==0)),ix[:,13])
        assert np.array_equal(np.add.reduceat(data[:,17],np.flatnonzero(data[:,1]==0)),ix[:,15])
        times=e[ix[:,1]+ix[:,2]==1024,11]
        assert len(times)==2
        wall=times.sum()
        lats=np.repeat(e[:,11]-a[:,2],ix[:,2])
        assert len(lats)==T
        pnum=len(a)
        start_end=(a[:,4]-a[:,3]).sum()
        gpu_base=start_end+(data[:,11]-data[:,8]-data[:,14]).sum()
        idle=data[:,12].sum()
        competition=data[:,14].sum()
        slot_wait=data[:,13].sum()
        service=(data[:,7]-data[:,6]).sum()
        assert abs(wall-(gpu_base+idle+competition))<1e-7
        assert service+slot_wait<=wall+1e-7
        qps=T*1e3/wall
        rates=dict(qps=qps,qps0=1024000/times[0],qps1=1024000/times[1],mean_ms=lats.mean(),p99_ms=np.quantile(lats,.99),
                   vram_gib=footprint,useful_gbs=useful*qps/1e9,wire_gbs=wire*qps/1e9,pool_mib=pool/256,
                   idle_ms=idle/pnum,contention_ms=competition/pnum,stall_ms=slot_wait/pnum,
                   media_ms=service/pnum,overhead_ms=data[:,21:].sum()/pnum)
        archived=next(x for x in csvrows(OLD/"analysis/paired.csv") if x["group"]==g and x["variant"]==variant)
        assert (int(archived["b"]),int(archived["w"]))==(b,w)
        np.testing.assert_allclose(list(rates.values()),[float(archived[k]) for k in rates],atol=1e-8,rtol=1e-11)
        result.append(dict(**cap,variant=variant,w=w,resident_bytes=resident,scratch_bytes=scratch,
                           **rates,gpu_ms=gpu_base/pnum,gpu_only_qps=T*1e3/gpu_base,
                           gpu_only_useful_gbs=useful*T/gpu_base/1e6,gpu_only_wire_gbs=wire*T/gpu_base/1e6,
                           service_wire_gbs=wire*T/service/1e6,service_pct=100*service/wall,
                           receiver_duty_pct=100*wire*T/wall/1e6/RX))
    return result

if __name__=="__main__":
    results=ceilings("boundary",48,"edge-001")+ceilings("geometric",64,"gpu-001")
    output=csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator="\n")
    output.writeheader()
    output.writerows(results)
