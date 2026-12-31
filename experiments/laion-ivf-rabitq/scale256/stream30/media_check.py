"""Validate page admission, replacement, barriers, tail resource usage, and the actual wait fixture."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import media

ROOT=Path("build/cube_scale/stages")
C=media.COLD
NO=None


def check():
    # One cold cached hit, one raw request merged in flight, one ordinary raw miss;
    # page 99 was replaced after physical issue. Re-entry of retained cold pages is a hit.
    data=media.prepare([[.01,.025,.001,.001,.05]],[[[C,99],[C,1],[1,2],[],None]],
                       [[[],[],[C,1,3],[2],[]]])
    r=media.run(data,[[0.]], [0],1,trim=0)
    assert (r["cold_spec_issued"],r["raw_spec_issued"],r["raw_spec_waste"])==(1,3,1)
    assert r["cold_need_cached"]==1 and r["raw_need_inflight"]==1 and r["raw_need_miss"]==1
    assert r["raw_need_cached"]==1 and r["physical_return_pages"]==5
    # Unsubmitted speculation can be cancelled only while QD or the per-slot budget blocks issue.
    data=media.prepare([[.01,.002,.001]],[[[1,2,3],[],None]],[[[],[3],[]]])
    r=media.run(data,[[0.]], [0],1,trim=0,page_budget=1)
    assert r["raw_spec_issued"]==1 and r["raw_spec_waste"]==1 and r["raw_queued_cancelled"]==1
    assert r["raw_need_miss"]==1 and r["raw_demand_issued"]==1
    # Unused speculative transactions share a real sense unit, carry over to the next job,
    # and keep consuming capacity even after a job returned to its caller.
    data=media.prepare([[.001,.001],[.001,.001]],[[[0,20000,40000],None],[None,None]],[[[],[]],[[60000],[]]])
    r=media.run(data,[[0.],[.003]], [0,1],1,trim=0)
    np.testing.assert_allclose(r["done_ms"],[.002,.08202133333333333],atol=1e-13)
    np.testing.assert_allclose(r["drain_ms"],[.06102133333333333,.08202133333333333],atol=1e-13)
    assert not media.isolate(data)["no_tail"] and r["raw_spec_waste"]==3 and r["buffer_peak_pages"]==4
    # Same request in two jobs causes two physical reads; buffers are private.
    r=media.run(media.prepare([[.001,.001]],[[None,None]],[[[C],[]]]),
                    [[0.],[0.]], [0,0],2,trim=0)
    assert r["physical_return_pages"]==2 and r["outstanding_max"]==2
    np.testing.assert_allclose(r["done_ms"],[.022021333333333333,.042021333333333333],atol=1e-13)
    # 20k global credits, demanded addresses outrank unsubmitted speculative work.
    data=media.prepare([[.001,.001,.2]],[[np.arange(20100),[],None]],[[[],[20200],[]]])
    r=media.run(data,[[0.]], [0],1,trim=0)
    assert r["outstanding_max"]==20000 and r["raw_queued_cancelled"]==100
    assert r["raw_spec_issued"]==r["raw_spec_waste"]==20000 and r["raw_demand_issued"]==1
    assert r["physical_return_pages"]==20001
    rng=np.random.default_rng(54821)
    nr=8
    spec=[];demands=[]
    for i in range(nr):
        a=rng.choice(1000,80+i*13,replace=False)
        spec.append([a[:80],np.unique(np.r_[a[40:],C+a[:10]]),[],None])
        demands.append([None,None,np.unique(np.r_[a[42:],C+a[:10],20000+np.arange(10)]),None])
    data=media.prepare(rng.uniform(.07,.24,(nr,4)),spec,demands)
    groups=528
    rows=rng.integers(0,nr,groups,dtype="i4")
    ts=np.cumsum(rng.uniform(.01,.65,groups*2)).reshape(groups,2)
    cases=0
    for trim in (0.,.2,.31):
        for cap in (0,90,99999):
            for opt in (False,True):
                full=media.run(data,ts,rows,1,opt,trim,page_budget=cap,fast=False)
                quick=media.run(data,ts,rows,1,opt,trim,page_budget=cap)
                for k in full:
                    np.testing.assert_allclose(full[k],quick[k],rtol=1.e-12,atol=1.e-11,err_msg=k)
                cases+=1
    return dict(single_lane_exact_counter_and_timing_cases=cases,cached_inflight_missing_waste="checked",real_tail_cross_query_contention=True,
                credit_bound=20000,queued_cancellations=100,query_private_cache=True)


def cube_reference():
    sys.path.insert(0,str(media.HERE.parent/"cube_scale"))
    import cube
    from sweep import arrivals
    with np.load(ROOT/"30m.fixed.b4.npz") as f:base=dict(f)
    orig=cube.prepare(base)
    g=base["gpu_ms"]; nr=len(g)
    demands=[[base["pages"][lo:hi] for lo,hi in wave]+[None] for wave in base["wave_offsets"]]
    data=media.prepare(g,[[None]*3 for _ in range(nr)],demands)
    iso=media.isolate(data,prefetch=False)
    assert iso["no_tail"]
    np.testing.assert_allclose(iso["service_ms"],orig["isolated_ms"],atol=1e-9,rtol=0)
    cases=0
    for w,label in [(1,"serial"),(2,"natural")]:
        for frac in [0,.2]:
            ts,rows=arrivals(4,720,12933,.8)
            prev=cube.run(orig,ts,rows,w,label,trim=frac)
            start=time.perf_counter()
            new=media.run(data,ts,rows,w,False,frac)
            took=time.perf_counter()-start
            for field in ("completed_qps","p99_ms","tier_GBps","gpu_busy","media_busy","physical_return_pages",
                          "outstanding_mean","outstanding_max","gpu_media_overlap"):
                np.testing.assert_allclose(new[field],prev[field],rtol=3e-11,atol=1e-9,err_msg=field)
            cases+=1
    data=media.prepare([[0.,0.],[0.,0.]],[[None,None],[None,None]],[[np.arange(64000),None],[np.arange(256000),None]])
    t=media.isolate(data,False)["service_ms"]
    gb=(256000-64000)*4096/(t[1]-t[0])/1e6
    np.testing.assert_allclose(gb,3072.,rtol=1e-6)
    return dict(old30m_b4_isolated_equal_tick=nr,old30m_shared_controller_equal_fields=cases,
                old30m_720qps_0p8s_trial_cpu_seconds=took,streaming_balanced_GBps=gb)


if __name__=="__main__":
    result={**check(),**cube_reference()}
    print(json.dumps(result,indent=2),flush=True)
    (media.BUILD/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
