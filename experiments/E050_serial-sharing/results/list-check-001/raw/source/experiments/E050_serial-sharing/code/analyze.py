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

def main():
    runs=sys.argv[1:]
    grid,sens,bybatch=ledger(runs)
    look={(r['method'],r['level'],r['B']):r for r in grid}
    assert len(grid)==len(look)
    if len(grid)==146:
        assert set(look)=={(r['method'],l,int(r['B'])) for r in read(ROOT/'experiments/E049_original-serial/analysis/grid.csv') for l in ['L0','L1']}
    def choose(pred):
        groups=defaultdict(list)
        for r in grid:
            if pred(r):groups[r['method'],r['level']].append(r)
        return [max(rr,key=lambda r:r['qps']) for k,rr in sorted(groups.items())]
    best=choose(lambda r:r['status']=='pass')
    full=choose(lambda r:r['status']=='pass' and r['full_mean_ms']<=10)
    if sens and ('spann','L0',1) in look:
        for r in grid:
            if r['method']=='bang' and r['status']=='pass':
                ref=next(x for x in best if x['level']==r['level'] and x['method']=='spann')
                gap=(1024e6/ref['qps']-r['wall_ms']*1000)/r['waves']
                headroom=1000*(10-r['mean_ms'])/r['waves_weighted']
                r.update(qps_headroom_us_wave=gap,latency_headroom_us_wave=headroom,joint_headroom_us_wave=min(gap,headroom))
    both=[]
    for (m,lv,b),r in look.items():
        if lv!='L0' or (m,'L1',b) not in look:continue
        s=look[m,'L1',b]
        if 'qps' not in r or 'qps' not in s:continue
        assert (r['useful_Bq'],r['recall'])==(s['useful_Bq'],s['recall'])
        assert r['pages_q']>=s['pages_q'],(m,b)
        both.append(dict(method=m,B=b,qps_L0=r['qps'],qps_L1=s['qps'],both_pass=r['status']==s['status']=='pass',
            qps_change_pct=100*(s['qps']/r['qps']-1),pages_saved_pct=100*(1-s['pages_q']/r['pages_q']),
            **{k+'_delta_L1_minus_L0':s[k]-r[k] for k in ['mean_ms','useful_GBs','any_pct','planner_us_batch','app_us_batch','ftl_us_batch','hbf_us_batch','pages_q','sense_q']}))
    for name,rows in [('grid',grid),('best',best),('full_fit',full),('paired',both),('batches',bybatch),('bang_sensitivity',sens),
                      ('b64',[r for r in grid if r['B']==64]),('unconstrained',choose(lambda r:r['status']!='vram'))]:
        if rows:save(A/(name+'.csv'),rows)
    print('total',len(grid),Counter(r['status'] for r in grid))
    for title,rows in [('main',best),('full',full)]:
        for r in rows:
            print(title,r['label'],*(round(r[k],4) for k in ['qps','mean_ms','full_mean_ms','useful_GBs','any_pct','planner_us_batch','hbf_us_batch']))
if __name__=='__main__':main()
