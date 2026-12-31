"""T080. Verify all phase counters, E022-based GPU bills and the three application diagnostics."""
import independent as ind
from independent import V,E,ROOT,exp,read,rows,guard,sha,ticks,close,source,summarize,hz
import numpy as np
import json,csv,sys
cfg=read(E/'configs/grid.json')
RID=sys.argv[1] if len(sys.argv)>1 else 'replay-001'
R=E/'results'/RID/'raw'
manifest=read(R.parent/'run.json')
assert manifest['status']=='completed' and manifest['exit_code']==0
assert manifest['source_versions']['git']=='c58dd196480cca6343c08d92487a59fa3953a584'
assert manifest['working_directory']==str(ROOT)
assert manifest['environment']['lock']=='/tmp/anns-e027-replay.lock'
assert manifest['started_at']<manifest['finished_at']
assert set(manifest['raw_paths'])==set(manifest['raw_sha256'])==set(str(p.relative_to(ROOT)) for p in R.iterdir() if p.is_file())
dig={**manifest['source_versions']['sha256'],**manifest['dataset']['sha256'],**manifest['raw_sha256']}
for p,h in dig.items():assert sha(ROOT/p)==h,p
print('PASS',RID,len(dig),'unique archive hashes')
x=np.load(R/'timeline.npz')
def app(case):return (True,x[case],x[case+'_stat'])
ind.source=app
obs=ind.metrics(['nobank_span','faster_span','faster_nobank_span'])
prev=np.load(V/'independent.npz')
obs.update(dict(prev))
cases=list(cfg['configs'])+list(cfg['diagnostics'])
results={(r['case'],str(r.get('rep','both'))):r for fn in ['grid.csv','passes.csv'] for r in rows(R/fn)}
assert len(results)==3*len(cases)==33
cuts=np.load(guard(exp(25)/'results/gpu-001/raw/trace.npz'))['cuts']
def compare(row,vals):
    for k,y in vals.items():
        if isinstance(y,(int,np.integer)):assert y==int(row[k]),(k,row[k],y)
        else:close(row[k],y,tol=1.e-6)
def check(case):
    both=obs[case+'_0']+obs[case+'_1']
    for rep,d in zip(('0','1','both'),[obs[case+'_0'],obs[case+'_1'],both]):
        r=results[case,rep]
        stats=summarize(d)
        compare(r,stats)
        if rep!='both':
            m=x[case+'_meter'][int(rep)]
            assert np.array_equal(m,d[[13,7,6,12,8,9,10,11]])
            s=x[case+'_stat'][int(rep)]
            np.testing.assert_array_equal(ticks(s[[0,1,2,3,4,5,9]]),d[[0,1,4,5,3,2,11]])
            assert s[8]==stats['pages'] and s[7]==20000
            assert s[6]==(0 if case.startswith('supply') else 1048576)
        if case.startswith('supply'):
            assert all(r[k]=='' for k in ['qps','mean_ms','p99_ms','wall_us','front_us','score_us','other_us','wait_us','contention_us'])
    if case.startswith('supply'):return
    rid,key=cfg['configs'].get(case,cfg['configs']['head_span'])
    origin=exp(22)/'results'/rid/'raw'
    o,=[r for r in rows(guard(origin/'grid.csv')) if r['key']==key]
    z=np.load(guard(origin/'timeline.npz'))
    bills={(int(r['i']),int(r['j'])):r for r in rows(guard(origin/'bills.csv')) if all(r[k]==o[k] for k in ('ref_run','case','path'))}
    assert len(bills)==64
    if case in cfg['configs']:
        assert np.array_equal(x[case],z[key]) and np.array_equal(x[case+'_stat'],z[key+'_stat'])
    meta=x[case+'_meta'];work=x[case+'_work']
    assert np.array_equal(meta[:,3],cuts[:-1]) and np.array_equal(meta[:,1],np.diff(cuts))
    log=x[case];mult=.5 if 'faster' in case else 1.
    charges=[];nr=0
    for b,m in enumerate(meta):
        i=int(m[0]);cost=bills[i,0]
        front=(float(cost['front_ms'])+float(cost['prep_ms'])+.010)*mult
        close(m[4],front)
        close(m[7],float(cost['prep_ms'])*mult)
        a=log[log[:,0]==i]
        assert a.shape==(2,26) and list(a[:,1])==[0.,1.]
        assert np.array_equal(a[:,[2,3,4]],np.tile(a[0,[2,3,4]],(2,1)))
        close(a[0,4]-a[0,3],front)
        latency=a[1,10]-a[0,2]
        total=np.zeros(2)
        for j in (0,1):
            bill=bills[i,j];cnt=int(bill['scored']);nr+=cnt
            def mv(k):return float(bill[k+'_ms'])*mult
            core=max(mv('free'),1040*cnt/4.8e9)
            busy=max(core,mv('busy'),1040*cnt/1.8e9)
            expected=(mv('cq'),core,mv('tail'),0.,busy,0.)
            np.testing.assert_allclose(work[2*b+j],expected,rtol=1.e-12,atol=1.e-12)
            y=a[j]
            close(y[8]-y[7],mv('cq'));close(y[10]-y[9],mv('tail'))
            close(y[9]-y[8],core+y[12]);close(y[16],core);close(y[17],busy)
            total+=np.array([core,mv('cq')+mv('tail')])
        charges.append([front,*total,a[:,11].sum(),a[:,12].sum(),latency])
    assert nr==int(o['scored'])
    for rep,c in [('0',charges[:16]),('1',charges[16:]),('both',charges)]:
        r=results[case,rep]
        vals=np.asarray(c)
        cost=vals[:,:5].mean(0)*1000;period=cost.sum()
        close(period,float(r['wall_us']),tol=2.e-6)
        close(float(r['qps']),64e6/float(r['wall_us']))
        metrics=dict(zip(('front_us','score_us','other_us','wait_us','contention_us'),cost))
        metrics.update(mean_ms=vals[:,5].mean(),p99_ms=np.percentile(np.repeat(vals[:,5],64),99))
        compare(r,metrics)
    print('PASS',case,'64 re-priced slabs, GPU + media identities')
for c in cases:check(c)
print('PASS all',len(cases),'cases, 33 rows,',sum(int(results[c,'both']['pages']) for c in cases),'requests')
