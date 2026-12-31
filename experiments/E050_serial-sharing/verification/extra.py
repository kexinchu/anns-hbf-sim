"""Check auxiliary service penalties, alternate BANG calibration and RUMMY paired prices."""
from audit import (A, R, N, ROOT, C, TICK, archived, check, check_receipt, csvrows, eq,
                   inp, math, np, read, table_by_label, timing)

assert __debug__
grid=table_by_label(A/'grid.csv')
receipts=csvrows(A/'runs.csv')
assert {row['run'] for row in receipts}=={p.parent.name for p in R.glob('*/run.json')}
for row in receipts:
    d=read(R/row['run']/'run.json')
    check(row,command=d['command'],status=d['status'],exit_code=d['exit_code'],start=d['started_at'],
          end=d['finished_at'],resource=d['environment']['resource'])
    check_receipt(row['run'])
print('All recorded invocations and hashes:',dict(C))

waves={}
for row in csvrows(R/'bang-online-001/raw/batches.csv'):
    key=(row['level'],int(row['B']))
    w=waves.setdefault(key,[])
    assert len(w)==int(row['batch'])
    w.append(int(row['waves']))
def graph(b,l):
    key=f'bang_b{b}_{l}'
    r=grid[key]
    d=read(R/r['run']/'raw'/(key+'.json'))
    return np.array([(y-x)/TICK for x,y in d['batches']]),d,inp.npz(ROOT/r['source'])

extra=csvrows(A/'extra_time.csv')
for r in extra:
    delta=float(r['extra_us_wave'])
    level=r['level']
    ref=max(float(p['qps']) for p in grid.values() if p['status']=='pass' and p['method']=='spann' and p['level']==level)
    options=[]
    for (l,b),perbatch in waves.items():
        if l!=level: continue
        d=read(R/'clock-bang-001/raw'/f'bang_b{b}_{l}.json')
        adjusted=[(y-x)/TICK+delta*w for (x,y),w in zip(d['batches'],perbatch)]
        u=timing(adjusted,b)
        if u['mean_ms']<=10:
            options.append((u['qps'],b,u['mean_ms']))
    q,b,mean=max(options)
    check(r,mean_ms=mean,best_B=b,qps=q,spann_qps=ref,faster=int(q>ref))
print('Per-wave penalty sweep:',len(extra),'rows verified')
bs=R/'bang-sensitivity-001/raw'
cal=csvrows(bs/'runs.csv')
for r in cal:
    b,l,rep=int(r['B']),r['level'],int(r['rep'])
    lat,d,z=graph(b,l)
    v=inp.npz(inp.P47/'graph-sensitivity-001/raw'/f'bang_b{b}_r{rep}'/f'bang_b{b}.npz')
    eq(v['useful_bytes'],z['useful_bytes'])
    app=np.bincount(v['batch'],sum(inp.inherited(v,k) for k in ('pre','overlap','post')))
    fixed=lat-z['raw_batch_us']
    new=fixed+app
    check(r,**timing(new,b),app_us=app.sum(),fixed_us=fixed.sum(),useful_GBs=z['useful_bytes'].sum()/new.sum()/1000,
          any_pct=d['wire_any_ps']/new.sum()/1e4)
    if int(r['primary']):
        inp.near(lat,new)
winners=csvrows(bs/'winners.csv')
for r in winners:
    source=[p for p in cal if p['level']==r['level'] and float(p['mean_ms'])<=10 and
            (r['policy']=='mean' or float(p['full_mean_ms'])<=10) and
            (int(p['primary']) if r['scenario']=='main' else r['scenario']=='rep'+p['rep'])]
    best=max(source,key=lambda p:float(p['qps']))
    assert all(r[k]==v for k,v in best.items())
print('BANG calibration:',len(cal),'prices,',len(winners),'selection checks')
for run in ('list-paired-001','list-paired-002'):
    src=R/run/'raw'
    for r in csvrows(src/'paired.csv'):
        b,l=int(r['B']),r['level']
        k=f'rummy_b{b}_{l}'
        row=grid[k]
        clock=R/row['run']/'raw'/(k+'.json')
        trace=ROOT/row['source']
        assert archived(clock)==r['original_clock'] and archived(trace)==r['original_trace']
        z=inp.npz(trace)
        new=inp.npz(src/l/'traces'/f'rummy_b{b}.npz')
        for key in ('spans','cuts','scored_n','useful_bytes','batch','answer_sha'):
            eq(new[key],z[key])
        old=(z['pre_us']+z['post_us']).sum()
        updated=sum(inp.inherited(new,t).sum() for t in ('pre','overlap','post'))
        wall=read(clock)['wall']/TICK
        q=N*1e6/(wall-old+updated)
        check(r,paired_qps=q,original_qps=N*1e6/wall,change_pct=100*(q*wall/(N*1e6)-1),
              old_app_ms=old/1000,paired_app_ms=updated/1000)
        print(run,k,'repriced QPS',round(q,2))
print('PASS: auxiliary records, sensitivity curves and paired robustness checks.')
