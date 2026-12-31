"""Validate frozen answers, per-issue semantics, staging, width limits and bills."""
from list_layout import *
import csv
def audit(run):
    m=json.loads((run/'run.json').read_text())
    assert m['status']=='completed' and m['exit_code']==0
    out=[]
    for p in (run/'raw/traces').glob('*.npz'):
        assert m['raw_sha256'][str(p.relative_to(ROOT))]==sha(p)
        with np.load(p) as data:d=dict(data)
        mth=str(d['method']);B=int(d['B']);nb=len(d['batch_size']);nr=len(d['batch'])
        first=np.r_[True,np.diff(d['batch'])!=0]
        last=np.r_[np.diff(d['batch'])!=0,True]
        spans=d['spans'];nc=np.diff(d['cuts']);work=d['scored_n']
        assert np.array_equal(np.add.reduceat(spans[:,1],d['list_cuts'][:-1]),nc)
        assert nr==len(nc) and first.sum()==last.sum()==nb
        assert np.array_equal(d['batch_size'],[hi-lo for lo,hi in batches(mth,B)])
        assert np.all(d['useful_bytes']<=4096*np.add.reduceat(nc,np.where(first)[0]))
        assert np.all(d['useful_bytes']<=1024*np.add.reduceat(work,np.where(first)[0]))
        assert int(d['hits_q'].sum())==(9735 if mth=='spann' else 9745)
        if d.get('capacity_only',False):
            assert int(d['private_bytes'])>(7<<30) and mth=='spann' and B==256
            continue
        assert d['answer_sha']==signature(d['answers']) and np.array_equal(d['hits_q'],hits(d['answers'],inputs()[1]))
        assert np.array_equal(d['overlap_bytes'][~first],1040*work[~last])
        assert np.array_equal(d['post_bytes'][last],1040*work[last])
        assert np.all(d['pre_us'][~first]==0) and np.all(d['post_us'][~last]==0)
        assert np.all(d['overlap_us'][first]==0)
        for t in ('pre','overlap','post'):
            assert np.all(d[t+'_host_us']<=d[t+'_us']+1e-6)
        def total(s):return sum(d[t+s].sum() for t in ('pre','overlap','post'))/1000
        priv=int(d['private_bytes'])+32*int(nc.max());shared=int(d['shared_bytes'])
        maxw=min(nb,((7<<30)-shared)//priv)
        assert maxw>0
        if mth=='spann':
            assert nr==nb and priv>nc.max()*4096
        else:assert nc.max()<=8192 and priv>=2*8192*4096
        out.append(dict(run=run.name,method=mth,B=B,batches=nb,rounds=nr,hits=int(d['hits_q'].sum()),
            route_drift=int(d['directions'].sum()),pages=int(nc.sum()),pages_q=nc.sum()/N,
            useful_bytes=int(d['useful_bytes'].sum()),wire_ratio=d['useful_bytes'].sum()/(nc.sum()*4096),
            scored=int(work.sum()),pre_ms=d['pre_us'].sum()/1000,app_ms=total('_us'),host_ms=total('_host_us'),
            private_with_sq_cq=priv,shared=shared,max_W=int(maxw),source_sha=sha(p)))
    return out
if __name__=='__main__':
    dest=Path(sys.argv[1]);rows=[]
    for rid in sys.argv[2:]:rows+=audit(E/'results'/rid)
    assert len(set((r['method'],r['B']) for r in rows))==len(rows)
    with (dest/'audit.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for row in sorted(rows,key=lambda r:(r['method'],r['B'])):
            w.writerow(row)
            print(row['method'],row['B'],'W limit',row['max_W'],'pages/q',round(row['pages_q'],2),'wall GPU app ms',round(row['app_ms'],3),'route drift',row['route_drift'])
