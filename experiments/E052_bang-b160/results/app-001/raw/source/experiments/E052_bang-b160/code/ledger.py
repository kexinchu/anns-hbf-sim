"""End-to-end, per-query and paired statistics for E050. No time is hidden."""
from record import ROOT,E,sha,rel
import sys,json,csv
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
sys.path.append(str(ROOT/'experiments/E047_h200-comparison/code'))
from analyze47 import analyze,save
A=E/'analysis'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text())
def timing(us,b):
    q=np.repeat(us,b)[:1024]/1000
    return dict(qps=1024e6/us.sum(),mean_ms=q.mean(),p99_ms=np.quantile(q,.99,method='higher'),
                full_mean_ms=us[:1024//b].mean()/1000)
def ledger(runs):
    out=[];sens=[];batch_rows=[]
    for rid in runs:
        src=E/'results'/rid/'raw'
        run=load(src.parent/'run.json')
        assert run['status']=='completed'
        for fn,v in run['raw_sha256'].items():
            assert sha(ROOT/fn)==v,fn
        for h in load(src/'manifest.json')['jobs']:
            b=h['B'];name=h['name'];nb=h['nb'];m=h['method'];lv=h['level']
            assert h==load(src/(name+'.meta.json'))
            z=dict(method=m,level=lv,B=b,W=1,status='vram',recall=h['recall'],vram_GiB=h['vram']/2**30,
                   batch_count=nb,tail=1024%b,label=name,run=rid,source=h['source'])
            out.append(z)
            if h['status']=='vram':
                # Capacity-only inputs may have omitted max_pages but retained their cuts.
                with np.load(ROOT/h['source']) as f:
                    if 'cuts' in f:
                        peak=32*int(np.max(np.diff(f['cuts'])))
                        z['capacity_correction_B']=peak-h['sqcq']
                        z['vram_GiB']=(h['shared']+h['private']+peak)/2**30
                assert z['vram_GiB']>7
                continue
            assert z['vram_GiB']<=7
            d=load(src/(name+'.json'))
            z.update(analyze(h,1,d))
            z.update(pages_q=h['npages']/1024,sense_q=d['sense']/1024,rounds_batch=h['rounds']/nb,
                     useful_Bq=h['useful']/1024,planner_us_batch=h['planner_us']/nb,planner_us_round=h['planner_us']/h['rounds'],
                     app_us_batch=h['app_us']/nb,ftl_us_batch=(h['cq_us']+h['sq_us'])/nb,hbf_us_batch=d['live_time']/3e6/nb,
                     planner_pct=3e8*h['planner_us']/d['wall'],long_pages_q=h['long_bytes']/4096/1024)
            us=np.diff(d['batches'],axis=1).ravel()/3e6
            for k,v in timing(us,b).items():
                if k in z:assert np.isclose(z[k],v)
                z[k]=v
            z['status']='pass' if z['mean_ms']<=10 else 'latency'
            assert abs(z['gpu_ms']*1000-h['app_us']-h['sq_us']-h['cq_us'])<=h['rounds']/3e6+.00001
            assert abs(z['exposed_ms']*1000-nb*z['hbf_us_batch'])<=2*h['rounds']/3e6+.00001
            trace=ROOT/h['source']
            assert sha(trace)==h['source_sha']
            with np.load(trace) as f:
                grp=f['batch'].astype('i8')
                plan=np.bincount(grp,weights=f['planner_us'])
                work=np.bincount(grp,weights=f['pre_us']+f['post_us'])
            tab=np.loadtxt(src/(name+'.txt'),dtype='i8',ndmin=2)
            np.testing.assert_array_equal(grp,tab[:,1])
            assert (tab[:,4:6]==0).all()
            cost=np.bincount(grp,weights=tab[:,2]+tab[:,6])/3e6
            sizes=np.minimum(b,1024-b*np.arange(nb))
            rounds=np.bincount(grp)
            for j in range(nb):
                batch_rows.append(dict(label=name,batch=j,size=int(sizes[j]),rounds=rounds[j],latency_us=us[j],app_us=work[j],planner_us=plan[j],ftl_us=cost[j]-work[j],hbf_us=us[j]-cost[j]))
            if m!='bang':continue
            parts=[r for r in read(trace.parent.parent/'batches.csv') if int(r['B'])==b and r['level']==lv]
            assert len(parts)==nb
            np.testing.assert_allclose(plan,[float(r['planner_us']) for r in parts],atol=.01)
            waves=np.array([int(r['waves']) for r in parts])
            z['planner_us_wave']=plan.sum()/waves.sum()
            z['waves']=waves.sum();z['waves_weighted']=np.average(waves,weights=sizes)
            for mode,delta in [('no_plan',-plan),('online',np.zeros(nb)),('host_fence',np.array([float(r['sync_us']) for r in parts])-plan)]:
                times=us+delta
                t=timing(times,b)
                sens.append(dict(level=lv,B=b,mode=mode,planner_us_batch=(plan+delta).mean(),planner_us_wave=(plan+delta).sum()/waves.sum(),
                                 **t,pass_10ms=t['mean_ms']<=10,any_pct=d['wire_any_ps']*1e-4/times.sum(),useful_GBs=h['useful']/times.sum()/1000))
    return sorted(out,key=lambda t:(t['method'],t['level'],t['B'])),sens,batch_rows

