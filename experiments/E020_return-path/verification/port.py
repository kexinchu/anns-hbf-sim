"""Validate a stand-alone consumer port. Excludes GPU control work."""
from replay import *
from charge import compare_dict

def inspect(selected):
    folder=E/"results/port-001"
    m=manifest(folder);src=folder/"raw"
    for p in ("port.csv","stats.npy"):verify(m,src/p)
    points=rows(src/"port.csv")
    stats=np.load(src/"stats.npy")
    assert stats.shape==(25,2,10)
    observed={(r["payload"],float(r["rate_Gpairs"]),int(r["fifo_mib"])) for r in points}
    assert observed=={("selected",rate,cap) for rate in (1.05,1.2,2.) for cap in (16,20,24,28,32,40,64)}|{("full",1.2,cap) for cap in (32,40,48,64)}
    owners=json.loads((E/"results/owners-001/raw/summary.json").read_text())["batches"]
    count=0
    for j,(r,pair) in enumerate(zip(points,stats)):
        name=r["payload"]
        rate=float(r["rate_Gpairs"])
        buf=int(r["fifo_mib"])
        ms=pair[:,0].sum()
        useful=68008274*1024
        wire=31143678*4096 if name=="full" else useful
        exp=dict(ms=ms,useful_gbs=useful/ms/1e6,wire_gbs=wire/ms/1e6,
                 avg_qd=pair[:,5].sum()/ms,max_qd=pair[:,7].max(),
                 blocked_pct=pair[:,2].sum()*100/ms,peak_fifo_mib=pair[:,6].max()/1024)
        compare_dict(exp,r,j)
        assert exp["max_qd"]<=20000 and exp["peak_fifo_mib"]<=buf
        assert exp["wire_gbs"]<=buf*2**20/20000+1.e-8
        assert ms>=71473003/rate/1e6
        for rep,v in enumerate(pair):
            batch=[x for x in owners if x["rep"]==rep]
            n=sum(x["n"] for x in batch)
            words=sum(x["distinct"] for x in batch)
            eq=np.array([v[0],v[8],v[9]*HZ])
            np.testing.assert_allclose(eq,[sum(v[2:5]),n,4096*n if name=="full" else words*1024],atol=1e-7)
            if selected and j not in selected:continue
            ids,off,pgs,_,pairs,width=arrays(rep)
            np.testing.assert_array_equal(ids,[x["i"] for x in batch])
            assert np.array_equal(np.add.reduceat(pairs,off[:-1]),[x["pairs"] for x in batch])
            score=np.array([x["pairs"]/rate/1e6 for x in batch],"f8")
            out=np.zeros((len(ids),8),"i8")
            summary=np.zeros(10,"i8")
            args=pointer(off,pgs,width if name!="full" else None,pairs,None,score)
            library().stream_trace(16,buf*1024,0,*args,0,*pointer(out,summary),0)
            check_stats(summary,v)
            np.testing.assert_array_equal(out[:,4],ticks(score))
            count+=int(summary[8])
        if not selected or j in selected:print("replayed",j,name,rate,buf,"MiB",flush=True)
    print("PASS all",len(points),"port statistics,",count,"physical requests")
if __name__=="__main__":inspect({int(j) for j in sys.argv[1:]})
