"""One GPU and one serial batch receiver. Causal, bounded, priority to ready scoring."""
from pathlib import Path
import sys,csv,json
import numpy as np
sys.path.insert(0,"experiments/E012_bandwidth-prefetch/code")
from pipeline import replay
D=Path("experiments/E014_delivery-prefetch")
CFG=json.loads((D/"configs/pipeline.json").read_text())
DRAM=CFG["bus_gbs"]*1e6
M=CFG["work_per_pass"]
TRACE=Path("build/tier30/spann/staged/p35.npz")
FIELDS=["admit","prestart","published","receiving","landed","scoring","done"]


def schedule(pre,post,wait,wire,route_share,score_share,w):
    line=np.full((len(pre),len(FIELDS)),-1.)
    for a in range(0,len(pre),M):
        issue=serve=finish=a
        now=remaining=0.
        def advance(dt,share):
            nonlocal now,remaining,serve
            end=now+dt
            while serve<issue and end>now:
                if line[serve,3]<0:
                    line[serve,3]=now
                    remaining=wait[serve]
                # Preserve isolated service whenever GPU and receiver fit.
                rate=1. if share==0 else min(1.,(1.-share)*DRAM*wait[serve]/wire[serve])
                if rate==0. or remaining>(end-now)*rate:
                    remaining-=(end-now)*rate
                    break
                now+=remaining/rate
                line[serve,4]=now
                serve+=1
                remaining=0.
            now=end
        while finish<a+M:
            if finish<serve:
                line[finish,5]=now
                advance(post[finish],score_share[finish])
                line[finish,6]=now
                finish+=1
            elif issue<min(a+M,finish+w):
                line[issue,0]=0. if issue<a+w else line[issue-w,6]
                line[issue,1]=now
                advance(pre[issue],route_share)
                line[issue,2]=now
                issue+=1
            else:
                assert serve<issue
                if line[serve,3]<0:
                    line[serve,3]=now
                    remaining=wait[serve]
                now+=remaining
                line[serve,4]=now
                remaining=0.
                serve+=1
    assert np.all(line>=0) and np.all(np.diff(line,axis=1)>=-1e-9)
    assert np.all(line[:,4]-line[:,3]>=wait-1e-8)
    return line


def study(name,z,records,out,timelines):
    for arm,policy in enumerate(z["arms"]):
        pre=z["pre"][arm]
        post=z["post"][arm]
        wire=z["wire"][arm]
        useful=z["useful"][arm]
        pages=z["pages"][arm]
        pressure=np.minimum(1.,records*1024/(DRAM*post))
        for k,qd in enumerate(z["depths"]):
            wait=z["media"][arm,:,1,k]
            for w in CFG["window"]:
                # Offline measurements already hold every index plus two image buffers.
                # Reserve an additional full target, 9M int32 slot map, 16 B SQ, 8 B
                # CQ, sidecar and 8 MiB scratch for each extra admitted batch.
                per_slot=int(pages.max())*(4096+28)+9000000*4+(8<<20)
                peak=(float(z["peak"])+(w-1)*per_slot)/2**30
                fee=CFG["prefetch_fee_us"]*.001 if w>1 else 0.
                for mode,r in zip(CFG["modes"],[0.,0.,.25,.5,1.,1.]):
                    share=pressure
                    if mode=="ideal":share=np.zeros_like(pressure)
                    if mode=="exclusive":share=np.ones_like(pressure)
                    line=schedule(pre+fee,post,wait,wire,r,share,w)
                    latency=line[:,6]-line[:,0]
                    passes=line[M-1::M,6]
                    wall=passes.sum()
                    busy=(line[:,4]-line[:,3]).sum()
                    qps=len(pre)*4000/wall
                    reference=4000/(pre+post+wait).mean()
                    if mode=="ideal":
                        verify=replay(pre+fee,post,wait,w)
                        np.testing.assert_allclose(latency,verify["latency_ms"],atol=1e-8,rtol=0)
                    if w==1 or mode=="exclusive":
                        np.testing.assert_allclose(wall,(pre+post+fee+wait).sum(),atol=1e-7)
                    assert wall>=busy-1e-6 and wall>=(pre+post+fee).sum()-1e-6
                    key=f"{name}_{policy}_{qd}_{w}_{mode}"
                    if mode=="quarter":timelines[key]=line
                    out.append(dict(source=name,arm=policy,qd=qd,window=w,pressure=mode,
                        qps=qps,ratio=qps/reference,mean_ms=latency.mean(),p99_ms=np.percentile(latency,99),
                        mean_pre_ms=pre.mean()+fee,mean_post_ms=post.mean(),mean_score_share=share.mean(),
                        rx_busy_gbs=wire.sum()/busy/1e6,rx_util=busy/wall,e2e_gbs=wire.sum()/wall/1e6,
                        useful_gbs=useful.sum()/wall/1e6,link_fraction=wire.sum()/wall/1e6/3072,
                        vram_gib=peak,valid=peak<=CFG["vram_gib"],qps0=M*4000/passes[0],qps1=M*4000/passes[1]))
    print(name,"policies",len(z["arms"]),"checked independent W1 and ideal timelines",flush=True)


if __name__=="__main__":
    raw=Path(sys.argv[1])
    out=[]
    tables={}
    with np.load(TRACE) as tr:
        assert tr["columns"][9]=="rows_scored"
        records=tr["data"][:,9]
    for source in ["E011_gpu-delivery","E013_selective-return"]:
        with np.load(f"experiments/{source}/analysis/stages.npz") as z:
            study(source[:4],z,records,out,tables)
    with (raw/"policies.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    np.savez_compressed(raw/"timelines.npz",fields=FIELDS,**tables)
    print("finished",len(out),"scenarios,",len(tables),"primary timelines")
