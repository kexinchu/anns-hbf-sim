"""Independently enumerate every FIFO budget threshold and paired W2 control."""
from replay import *

def controls():
    name="control-001"
    provenance([name])
    control=rows(raw(name)/"control.csv")
    lines=np.load(raw(name)/"timelines.npz")
    fit=calibrated()
    stream=rows(E/"analysis/best.csv")
    clocks=media()
    p=np.load(PREV/"results/ticks-001/raw/projections.npz")
    count=0
    matched=set()
    for g,target_b in (("geometric",64),("boundary",48)):
        d,ix,base=group_data(g)
        projection=p[g]
        winners=[]
        for b,i in ix.items():
            peak=int(np.max(d[i,13]))
            groups=[pricing(seq,d,projection,clocks,None,fit,g,4096,"main")[0] for seq in i]
            for w in GRID["windows"]:
                overhead=base+(w-1)*(30_000_000+28*peak+2**22)
                limit=(7*GIB-overhead)//4096
                # Live batches always occupy a contiguous subarray of the
                # original pass. Generate all possible sums by prefix subtraction.
                meaningful=set()
                for seq in i:
                    pref=np.r_[0,d[seq,13].cumsum()]
                    for start in range(len(seq)):
                        for end in range(start+2,min(start+w,len(seq))+1):
                            n=int(pref[end]-pref[start])
                            if peak<=n<=limit:meaningful.add(n)
                expected=meaningful|{peak,limit,(limit>>8)<<8,4096*256,(4096+12*w)*256}
                expected={c for c in expected if peak<=c<=limit}
                official={int(x["pool_pages"]):x for x in control if x["group"]==g and int(x["b"])==b and int(x["w"])==w}
                assert expected==set(official)
                ok={}
                for cap in sorted(expected):
                    t=[play(seq,w,cap,False) for seq in groups]
                    x=stats(t,d,i,projection,w)
                    x.pop("pages_q");x.pop("records_q");x.pop("unique_q")
                    x["pool_mib"]=cap/256
                    x["vram_gib"]=(overhead+cap*4096)/GIB
                    assert x["vram_gib"]<=7
                    compare_row(x,official[cap],(g,b,w,cap),5e-6,2e-7)
                    count+=1
                    if cap==4096*256:
                        tag=f"{g}_{b}_{w}_equal"
                        check(np.vstack(t),lines[tag],tag,5e-6,2e-8)
                        matched.add(tag)
                    if x["mean_ms"]<=10:
                        assert official[cap]["status"]=="ok"
                        ok[cap]=(x,np.vstack(t))
                    else:assert official[cap]["status"]=="mean"
                if not ok:continue
                best=max(ok,key=lambda k:ok[k][0]["qps"])
                tag=f"{g}_{b}_{w}_best"
                check(ok[best][1],lines[tag],tag,5e-6,2e-8)
                matched.add(tag)
                winners.append((ok[best][0]["qps"],b,w,best))
                if (w,b)!=(2,target_b):continue
                for tag,c in [("best",best),("equal",4096*256)]:
                    x,t=ok[c]
                    winner=next(z for z in stream if z["group"]==g)
                    gain=100*(float(winner["qps"])/x["qps"]-1)
                    if tag=="equal":
                        differences=next(y for y in rows(E/"analysis/costs.csv") if y["group"]==g)
                        implied=dict(delta_pct=gain,p99_delta_pct=(float(winner["p99_ms"])/x["p99_ms"]-1)*100,
                                     removed_idle_us=1000*(x["idle_ms"]-float(winner["idle_ms"])),
                                     added_contention_us=1000*(float(winner["contention_ms"])-x["contention_ms"]),
                                     incremental_us=1000*float(winner["overhead_ms"]),
                                     net_saved_us=1000*(x["total_ms"]-float(winner["total_ms"]))/x["batches"])
                        compare_row(implied,differences,"paired costs",1e-4,2e-6)
                    print(g,b,tag,"candidates",len(expected),"eligible",len(ok),"adjacent thresholds",len(meaningful),"pool pages",c,
                          "MiB",x["pool_mib"],"GiB",x["vram_gib"],"QPS",x["qps"],"mean",x["mean_ms"],
                          "P99",x["p99_ms"],"useful GB/s",x["useful_gbs"],"stream gain %",gain)
        qps,b,w,c=max(winners)
        best_saved=next(r for r in rows(E/"analysis/paired.csv") if r["group"]==g and r["variant"]=="whole_tuned")
        compare_row(dict(qps=qps,b=b,w=w,pool_mib=c/256),best_saved,"whole tuned",5e-6,2e-7)
        print(g,"best intact",qps,b,w,c)
    assert count==len(control) and set(lines.files)==matched|{"columns"}
    print("PASS all intact controls",count,"timelines",len(matched))
if __name__=="__main__":controls()
