"""Recompute all fee points from archived timelines, optionally replay chosen page streams."""
from grid import *
from replay import check_direct
def verify_fees(sample):
    prev=E/"results/primary-001/raw"
    src=E/"results/fee-001/raw"
    m=manifest(src.parent)
    for p in ("fees.csv","timeline.npz"):verify(m,src/p)
    evidence=rows(src/"fees.csv")
    assert len(evidence)==16 and {(x["path"],int(x["fee_ps"])) for x in evidence}=={
        (p,u) for p in ("engine","direct") for u in (0,25,50,100,250,500,1000,2000)}
    root=np.load(prev/"timeline.npz")
    data=np.load(src/"timeline.npz")
    points=rows(prev/"grid.csv")
    total=0
    for x in evidence:
        u=int(x["fee_ps"]);mode=x["path"]
        orig=max((r for r in points if r["path"]==mode and r["status"]=="ok"),key=lambda r:float(r["qps"]))
        key=orig["key"];prefix=mode+str(u)
        timings=data[prefix];stats=data[prefix+"_stat"];args=root[key+"_inputs"]
        if u==0:
            assert np.array_equal(timings,root[key]) and np.array_equal(stats,root[key+"_stat"])
        np.testing.assert_array_equal(timings[:,[0,11,12,13,14,15]],root[key][:,[0,11,12,13,14,15]])
        request=[];elapsed=received=0
        for rep,(a,b,t) in enumerate(zip(np.split(timings,2),np.split(args,2),stats)):
            lat,wall=timeline(a,b,b[:,0],None,None,True)
            eqt(t[0],wall)
            assert t[6]<=65536 and t[7]<=20000 and t[8]==a[:,12].sum()
            assert np.all(a[:,7]-a[:,5]>=a[:,11]+a[:,12]*u*1.e-9-1.e-8)
            assert wall>=np.sum(a[:,11])+t[8]*u*1.e-9
            assert abs(wall-sum(t[2:5]))<1.e-8
            request.extend(np.repeat(lat,64));elapsed+=wall;received+=t[8]
            if prefix in sample:
                total+=check_direct(rep,0,64,a,t,b[:,6],"mask",u)
        assert received==31143678 and len(request)==2048
        expected=dict(added_us_batch=received*u/32.e6,qps=2048000/elapsed,mean_ms=np.mean(request),
                      p99_ms=np.quantile(request,.99),useful_gbs=68008274*1024/elapsed/1.e6,
                      avg_qd=stats[:,5].sum()/elapsed)
        compare_dict(expected,x,prefix)
        assert x["status"]==("ok" if expected["mean_ms"]<=10 else "mean")
    print("PASS 16 fee points, 2 zero-fee bitwise control matches and",total,"physical pages")
if __name__=="__main__":verify_fees(set(sys.argv[1:]))
