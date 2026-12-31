from analyze47 import *
dest=E/'analysis/main'
def read(name):
    with (dest/(name+'.csv')).open() as f:return list(csv.DictReader(f))
rr=read('grid')
def full(r):
    a=json.loads((E/'results'/r['run']/'raw'/(r['label']+'.json')).read_text())
    B=int(r['B']); latency=np.diff(np.array(a['batches']),axis=1).ravel()/3e9
    n=1024//B
    return dict(full_batches=n,tail=1024%B,full_mean_ms=float(np.mean(latency[:n])),tail_ms=latency[-1] if 1024%B else '',
                wall_max_ms=float(max(latency)))
def desc(r):
    k=['method','B','W','qps','recall','mean_ms','p99_ms','useful_GBs','wire_GBs','any_pct','channel_pct']
    v={a:r[a] for a in k}
    v.update(active_GBs=100*float(r['wire_GBs'])/float(r['any_pct']),payload_pct=100*float(r['useful_GBs'])/float(r['wire_GBs']),MB_q=float(r['useful_Bq'])/1e6)
    return v
envelope=[]
for m in sorted(set(r['method'] for r in rr)):
    valid=[r for r in rr if r['method']==m and r['qps']]
    for ms in (1,2,3,4,5,6,7,8,9,10,12,15,20,50):
        c=[r for r in valid if float(r['mean_ms'])<=ms]
        if c:envelope.append(dict(limit_ms=ms,**desc(max(c,key=lambda r:float(r['qps'])))))
save(dest/'latency_budget.csv',envelope)
save(dest/'delivery.csv',[dict(view=label,**desc(r)) for label in ['b4w1','best','b64w2','strong'] for r in read(label) if r['qps']])
save(dest/'tails.csv',[dict(view=label,**desc(r),**full(r)) for label in ['best','unconstrained'] for r in read(label)])
summary=[]
for m in sorted(set(r['method'] for r in rr)):
    group=[r for r in rr if r['method']==m]
    summary.append(dict(method=m,shapes=len(set(r['B'] for r in group)),configs=len(group),**{key:sum(r['status']==key for r in group) for key in ['pass','latency','vram','window']}))
save(dest/'coverage.csv',summary)
extra=[]
for x in rows('cross-001'):extra.append(x)
save(dest/'profile_crosscheck.csv',extra)
if (E/'results/validate-nsys-001/raw/manifest.json').exists():save(dest/'paired_profile.csv',list(rows('validate-nsys-001')))
if (E/'results/sweep-pair-001/raw/manifest.json').exists():
    base=E/'results/sweep-pair-001/raw';split=[]
    for run in ('repeat1','repeat2'):
        sub=base/run
        for s in json.loads((sub/'manifest.json').read_text()):
            if s['invalid']:continue
            h=json.loads((sub/(s['name']+'.json')).read_text())
            d=json.loads((sub/(s['label']+'.json')).read_text())
            split.append(dict(run=run,B=h['B'],W=s['W'],**analyze(h,s['W'],d)))
    save(dest/'paired.csv',split)
log=[]
for f in sorted(E.joinpath('results').glob('*/run.json')):
    run=json.loads(f.read_text());log.append({k:run.get(k,'') for k in ['run_id','status','exit_code','started_at','finished_at','command','notes']})
save(E/'analysis/runs.csv',log)
print(summary)
