"""Workload service model: scalar work oracle, online reservations and legacy differential."""
import copy,json,pathlib,subprocess,sys
exe=str(pathlib.Path(sys.argv[1]).resolve());out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
jobs=[[0],[1,2,3]]
def cost(n,dim):
    # Explicit coordinate groups, independent of the production ceil expression.
    cycles=0
    for _ in range(n):
        for start in range(0,dim,32):
            assert len(list(range(start,min(start+32,dim))))<=32
            cycles+=1
    return cycles*1000

def check(rows,dim,counts):
    free=0;media={};computed={};seen=set();results=set()
    for r in rows:
        j=r.get('job')
        if r['event']=='media_done':media[j]=r['t']
        if r['event']=='reserve' and r['stage']=='compute':
            assert j not in seen;seen.add(j)
            assert r['t']==media[j]
            start=max(media[j],free);end=start+cost(counts[j],dim)
            assert (r['start'],r['end'])==(start,end)
            free=end;computed[j]=end
        if r['event']=='compute':assert r['t']==computed[j]
        if r['event']=='result':
            assert j not in results;results.add(j)
            expected=sorted([sum(((i*7+x*3)%31-(17*7+x*3)%31)**2 for x in range(dim)),i] for i in jobs[j])
            assert r['topk']==expected
    assert seen==results==set(range(len(counts)))
    assert rows[-1]==dict(event='summary',completed=len(counts),performance_ready=False)

def run(name,slots,mode,layout,data):
    r=subprocess.run([exe,str(slots),'4',mode,layout],input=data,text=True,capture_output=True,timeout=120)
    (out/(name+'.jsonl')).write_text(r.stdout);(out/(name+'.stderr')).write_text(r.stderr)
    (out/(name+'.status.json')).write_text(json.dumps({'exit':r.returncode})+'\n')
    assert r.returncode==0,r.stderr
    return r.stdout,r.stderr
negative=0
for layout,dim in [('u8-100',100),('u8-128',128),('f32-768',768)]:
    raw='0\n1 2 3\n'
    for slots in (1,2):
        a=run(f'{layout}-{slots}',slots,'mac32-v1',layout,raw)
        rows=list(map(json.loads,a[0].splitlines()));check(rows,dim,[1,3])
        for modification in ('duration','free','job'):
            bad=copy.deepcopy(rows);r=[x for x in bad if x['event']=='reserve' and x['stage']=='compute'][1]
            if modification=='duration':r['end']-=1000
            elif modification=='free':r['start']-=1;r['end']-=1
            else:r['job']=0
            try:check(bad,dim,[1,3])
            except (AssertionError,KeyError):negative+=1
            else:raise AssertionError('invalid compute trace accepted')
    # Equal work per job must preserve all old event times and exact results.
    raw='0 1 2\n3 4 5\n'
    a=run(f'{layout}-profile',2,'mac32-v1',layout,raw)
    b=run(f'{layout}-constant',2,str(cost(3,dim)),layout,raw)
    assert a==b
# Same-page jobs make the compute engine busy when the later job becomes ready.
jobs=[list(range(32)),list(range(32))]
a=run('compute-contention',2,'mac32-v1','u8-128',' '.join(map(str,jobs[0]))+'\n'+' '.join(map(str,jobs[1]))+'\n')
rows=list(map(json.loads,a[0].splitlines()));check(rows,128,[32,32])
reservations=[r for r in rows if r['event']=='reserve' and r['stage']=='compute']
assert any(r['start']>r['t'] for r in reservations), 'fixture must exercise compute waiting'
for args in [('1','4','mac32-v1'),('1','4','mac32-v2','u8-100'),('1','4','mac32-v1','bogus')]:
    r=subprocess.run([exe,*args],input='0\n',text=True,capture_output=True,timeout=5)
    assert r.returncode!=0 and not r.stdout;negative+=1
report={'online_heterogeneous_cases':6,'compute_contention_cases':1,'legacy_exact_pairs':3,'negative_checks':negative,
        'fit_performed':False,'paper_timing_validated':False,'hardware_calibrated':False,'performance_ready':False}
(out/'verdict.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
