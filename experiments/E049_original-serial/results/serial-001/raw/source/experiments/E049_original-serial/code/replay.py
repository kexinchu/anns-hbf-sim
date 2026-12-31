"""Replay only the 25 W1 workloads that overlap GPU work with a physical read."""
from record import *
from concurrent.futures import ThreadPoolExecutor
import csv,numpy as np
D=ROOT/'experiments/E047_h200-comparison'
def verified(f):
    rid=f.relative_to(D/'results').parts[0]
    r=json.loads((D/'results'/rid/'run.json').read_text())
    assert r['status']=='completed' and sha(f)==r['raw_sha256'][rel(f)],f
    return f
out=Path(sys.argv[1])
exe=verified(D/'results/build-001/raw/replay')
grid=D/'analysis/main/grid.csv'
shutil.copyfile(grid,out/'parent.csv')
rows=[r for r in csv.DictReader(grid.open()) if r['W']=='1']
assert len(rows)==73
def process(r):
    key=r['label'][:-3];m=r['method']
    src=D/'results'/r['run']/'raw'
    hpath=verified(src/(key+'.json'));h=json.loads(hpath.read_text())
    tab=verified(src/(key+'.txt'));assert sha(tab)==h['table_sha']
    p=np.loadtxt(tab,dtype='i8',ndmin=2)
    assert len(p)==h['rounds'] and np.sum(p[:,0])==h['npages']
    entry=dict(label=r['label'],method=m,B=h['B'],parent=r['run'],header=sha(hpath),table=sha(tab),overlap=int(p[:,4].sum()),source=rel(hpath))
    if r['status']=='vram':
        assert h['shared']+h['private']+h['sqcq']>7*2**30
        return dict(entry,action='vram')
    prior=verified(src/(r['label']+'.json'));d=json.loads(prior.read_text())
    assert d['nominal']==p[:,2::2].sum()
    assert not np.any(p[:,4:6]) if m not in ('bang','rummy') else np.any(p[:,4:6])
    if m in ('bang','rummy'):
        packet=ROOT/h['sq_file']
        assert sha(packet)==h['packed']
        cost=p.copy()
        if m=='rummy':
            start=np.r_[True,np.diff(p[:,1])!=0]
            last=np.r_[np.diff(p[:,1])!=0,True]
            assert np.all(p[start,4:6]==0)
            cost[~last,6:8]+=p[~start,4:6]
        else:cost[:,6:8]+=p[:,4:6]
        cost[:,4:6]=0
        assert np.array_equal(cost[:,2:].reshape(-1,3,2).sum((0,1)),p[:,2:].reshape(-1,3,2).sum((0,1)))
        tab2=out/(key+'.txt');np.savetxt(tab2,cost,fmt='%d')
        payload=subprocess.check_output([exe,tab2,packet,'1','fast'])
        (out/(r['label']+'.json')).write_bytes(payload);s=json.loads(payload)
        action='replay'
    else:s=d;action='unchanged'
    for k in ('nominal','live_time','wire_any_ps','wire_sum_ps','pages','rx','hits','sense','peak_qd'):
        assert s[k]==d[k],(key,k,s[k],d[k])
    assert s['gpu']==s['nominal'] and 0<=s['wall']-s['nominal']-s['live_time']<=2*len(p)
    print(key,action,round(1024*3e12/s['wall'],3),s['pages'],flush=True)
    return dict(entry,action=action,original=sha(prior),wall=s['wall'])
rows.sort(key=lambda r:-float(r['pages_q']))
with ThreadPoolExecutor(10) as pool:a=list(pool.map(process,rows))
(out/'manifest.json').write_text(json.dumps(dict(exe=rel(exe),executable=sha(exe),parent_sha=sha(grid),shapes=a),indent=2))
