"""Post-hoc only. Verify joint-001 against its five original tariff/score series."""
from grid import *
from replay import check_direct

def verify_joint(samples):
    known={}
    for rid in ("primary-001","detail-001"):
        src=E/"results"/rid/"raw"
        t=np.load(src/"timeline.npz")
        for v in rows(src/"grid.csv"):known[v["key"]]=v,t
    src=E/"results/joint-001/raw"
    m=manifest(src.parent)
    for part in ("joint.csv","timeline.npz"):verify(m,src/part)
    points=rows(src/"joint.csv")
    archive=np.load(src/"timeline.npz")
    assert len(points)==20
    keys={"direct_fine_64_0.515152_0_1","direct_faster_64_0.4375_0_1.5",
          "engine_extra_hw_64_0_0_1","engine_rate_64_0_0_0.6","engine_rate_64_0_0_0.7"}
    identifiers={k+"_"+str(m) for k in keys for m in (0,32,48,64)}
    assert set(archive.files)==identifiers|{k+"_stat" for k in identifiers} and samples<=identifiers
    batches=json.loads((E/"results/owners-001/raw/summary.json").read_text())["batches"]
    volume=[]
    for part in (batches[:16],batches[16:]):
        total=0
        for r in part:
            for val,count in enumerate(r["mask_hist"]):
                if val:
                    interval=bin(val)[2:].strip("0")
                    total+=len(interval)*count
        volume.append({"span":total,"mask":sum(r["distinct"] for r in part)})
    anchors=count=0
    for r in points:
        key=r["key"];old,t=known[key];policy=r["wire"]
        assert all(old[k]==r[k] for k in ("path","sm_fraction","score_speed","recall"))
        cap=int(r["fifo_mib"]);extra=int(r["readout_us"]);fee=int(r["fee_ps"])
        control=(policy=="mask")
        assert (policy,extra,fee)==(("mask",0,0) if control else ("span",2,250))
        assert not control or cap==64
        tag=key+"_"+str(0 if control else cap)
        identifiers.remove(tag)
        data=archive[tag];stats=archive[tag+"_stat"];tariff=t[key+"_inputs"]
        if control:
            np.testing.assert_array_equal(data,t[key])
            np.testing.assert_array_equal(stats,t[key+"_stat"])
            anchors+=1
        np.testing.assert_array_equal(data[:,[0,11,12,13,14,15]],t[key][:,[0,11,12,13,14,15]])
        lat=[];walls=[]
        for rep,(a,s,plan) in enumerate(zip(np.split(data,2),stats,np.split(tariff,2))):
            delay,end=timeline(a,plan,plan[:,0],None,None,True)
            eqt(end,s[0])
            assert abs(end-s[2:5].sum())<1.e-8
            assert s[6]<=cap*1024 and s[7]<=20000 and s[8]==a[:,12].sum()
            assert abs(s[9]*HZ-volume[rep][policy]*1024)<.001
            assert np.all(a[:,7]-a[:,5]>=a[:,11]+fee*a[:,12]/1.e9-1.e-8)
            assert end>=a[:,11].sum()+fee*s[8]/1.e9
            lat.extend(np.repeat(delay,64));walls.append(end)
            if tag in samples:count+=check_direct(rep,extra,cap,a,s,plan[:,6],policy,fee)
        elapsed=sum(walls);memory=float(old["vram_gib"])+(cap-64)/1024
        expected=dict(qps=2048000/elapsed,qps0=1024000/walls[0],qps1=1024000/walls[1],mean_ms=np.mean(lat),
                      p99_ms=np.quantile(lat,.99),wire_gbs=sum(x[policy] for x in volume)*1024/elapsed/1.e6,
                      useful_gbs=68008274*1024/elapsed/1.e6,vram_gib=memory,avg_qd=stats[:,5].sum()/elapsed)
        assert memory<=7 and r["status"]==("ok" if expected["mean_ms"]<=10 else "mean")
        compare_dict(expected,r,tag)
        print(tag,round(expected["useful_gbs"],3),"GB/s",flush=True)
    assert not identifiers and anchors==5
    print("PASS 20 post-hoc points, 5 bit-identical original controls,",count,"physical requests")
if __name__=="__main__":verify_joint(set(sys.argv[1:]))
