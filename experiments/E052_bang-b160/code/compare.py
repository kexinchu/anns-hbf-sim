"""Compare B160 within each level, retaining the measured native calibration spread."""
from ledger import *
parent=ROOT/'experiments/E050_serial-sharing'
result=E/'results'
graph,sync,batches=ledger(['clock-001'])
assert len(graph)==2 and len(batches)==14
reference=[r for r in read(parent/'analysis/grid.csv') if r['method']=='spann' and int(r['B'])==160]
assert len(reference)==2
for r in reference:
    src=parent/'results'/r['run']/'raw'
    p=src/(r['label']+'.json')
    assert sha(p)==load(src.parent/'run.json')['raw_sha256'][rel(p)]
    calc=analyze(load(src/(r['label']+'.meta.json')),1,load(p))
    for k in ['qps','mean_ms','p99_ms','useful_GBs','any_pct','wire_GBs']:
        np.testing.assert_allclose(calc[k],float(r[k]),rtol=1e-11)
    assert r['status']=='pass' and float(r['recall'])==9735/10240
source={r['level']:r for r in reference}
prices=result/'app-001/raw'
ratios=[]
measures=[]
for g in graph:
    level=g['level']
    assert g['status']=='pass' and g['recall']==9737/10240
    sp=source[level]
    fr=result/'full-001/raw'
    assert (fr/(g['label']+'.full.json')).read_bytes()==(result/'clock-001/raw'/(g['label']+'.json')).read_bytes()
    u=np.array([row['latency_us'] for row in batches if row['label']==g['label']])
    d=np.array([row['app_us']-row['planner_us'] for row in batches if row['label']==g['label']])
    assert len(u)==len(d)==7
    for meta in read(prices/'repeats.csv'):
        with np.load(prices/(meta['rep']+'.npz')) as data:
            charge=sum(np.maximum(data[k+'_us'],data[k+'_host_us']+data[k+'_bytes']/4.8e6) for k in ['pre','overlap','post'])
            app=np.bincount(data['batch'],weights=charge)
        duration=u+(app-d)
        row=timing(duration,160)
        row.update(useful_GBs=g['useful_GBs']*u.sum()/duration.sum(),any_pct=g['any_pct']*u.sum()/duration.sum())
        if int(meta['chosen']):np.testing.assert_allclose(duration,u,atol=1e-7)
        measures.append(dict(rep=meta['rep'],level=level,chosen=int(meta['chosen']),**row))
    ratios.append(dict(level=level,B=160,bang_qps=g['qps'],spann_qps=sp['qps'],spann_advantage_pct=(float(sp['qps'])/g['qps']-1)*100,
         bang_change_pct=(g['qps']/float(sp['qps'])-1)*100))
    g['experiment']='E052';sp['experiment']='E050'
save(A/'main.csv',[graph[0],source['L0'],graph[1],source['L1']])
save(A/'repeats.csv',measures);save(A/'paired.csv',ratios);save(A/'batches.csv',batches);save(A/'planner.csv',sync)
save(A/'runs.csv',[{k:load(p)[k] for k in ['run_id','command','started_at','finished_at','status','exit_code']} for p in sorted(result.glob('*/run.json'))])
for r in graph:
    print(r['label'],{k:round(r[k],5) for k in ('qps','mean_ms','p99_ms','full_mean_ms','vram_GiB','useful_GBs','wire_GBs','any_pct','sense_q','pages_q','rounds_batch','ftl_us_batch','planner_us_batch','hbf_us_batch')})
# Same six full batches only. No re-selection and no extrapolation of the final 64.
window=[]
for r in read(A/'main.csv'):
    root=E if r['experiment']=='E052' else parent
    d=load(root/'results'/r['run']/'raw'/(r['label']+'.json'))
    t=np.diff(d['batches'],axis=1).ravel()/3e9
    assert len(t)==7 and abs(float(r['full_mean_ms'])-t[:6].mean())<1e-8
    window.append(dict(label=r['label'],method=r['method'],level=r['level'],B=160,full_batches=6,
                  full_mean_ms=t[:6].mean(),full_qps=960e3/t[:6].sum(),tail_ms=t[-1],all_qps=1024e3/t.sum()))
save(A/'full_batches.csv',window)
