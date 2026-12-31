"""T057. Independent denominators and membership, computed from earlier raw workloads."""
import csv,hashlib,json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np

HERE=Path(__file__).resolve().parent
E=HERE.parent
P=E.parent
ROOT=P.parent
X=ROOT/'build/tier30/spann'
OLD=P/'E020_return-path'
E16=P/'E016_batch-flow/results/gpu-001/raw'
E17=P/'E017_accelerator-scaling/results/ticks-001/raw'
E18=P/'E018_streaming-slots/results/sim-001/raw'
E19=P/'E019_continuous-feed/results/refs-001/raw'
E20=OLD/'results/primary-001/raw'
rows=lambda p:list(csv.DictReader(p.read_text().splitlines()))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(p):
    meta=json.loads((p.parent.parent/'run.json').read_text())
    assert meta['exit_code']==0 and meta['status']=='completed'
    assert sha(p)==meta['raw_sha256'][str(p.relative_to(ROOT))],p
    return p
def source():
    a=np.load(E16/'trace.npz')
    d=a['data']
    labels=np.flatnonzero((d[:,2]==64)&(d[:,3]==0))
    labels=labels[np.argsort(d[labels,0]*1024+d[labels,1])]
    assert len(labels)==32
    assert np.array_equal(d[labels,0]*1024+d[labels,1],np.arange(0,2048,64))
    return labels,d
labels,d=source()
sequence=np.memmap(E16/'pages.i32','<i4','r')
def addresses(i):
    k,n=map(int,d[i,[20,13]])
    return sequence[k:k+n]
def useful(i):return int(d[i,21])*1024
def raw_bytes(i):return int(d[i,13])*4096
def limits():
    trace=np.load(guard(E16/'trace.npz'))
    guard(E17/'projections.npz');guard(E18/'pieces.npz')
    guard(E20/'grid.csv');guard(E20/'timeline.npz')
    old=rows(E20/'grid.csv')
    summary=json.loads(guard(E19/'summary.json').read_text())['groups']['64']['batches']
    assert list(labels)==[r['i'] for r in summary]
    frozen=np.load(X/'staged/p35.npz')
    heads=frozen['selected_heads']
    active=frozen['active']
    count=np.load(X/'directory.npz')['counts']
    gt=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    ans=frozen['answers']
    assert np.array_equal(ans[:1024],ans[1024:])
    assert np.array_equal(active[:1024],active[1024:])
    assert all(len(np.unique(a))==10 for a in ans)
    diff=np.count_nonzero(heads[:1024]!=heads[1024:])
    assert diff==87
    found=(ans[:,:,None]==np.tile(gt,(2,1))[:,None,:]).any(2).sum(1)
    # E016 concatenates variable-size answer groups in original measurement order.
    end=d[:,2].astype(int).cumsum()
    assert end[-1]==len(trace['answer'])
    width=np.zeros(16,np.int64)
    for m in range(1,16):
        touched=np.flatnonzero(m&(1<<np.arange(4)))
        width[m]=1+touched.max()-touched.min()
    for rep,part in enumerate(labels.reshape(2,16)):
        pages=vectors=wire=terms=hits=0
        for j,i in enumerate(part):
            n=int(d[i,13]);lo=rep*1024+64*j;ix=slice(lo,lo+64)
            assert np.array_equal(ans[ix],trace['answer'][end[i]-64:end[i]])
            a=addresses(i)
            assert hashlib.sha256(a).hexdigest()==summary[rep*16+j]['page_sha256']
            assert np.all(np.diff(a)>0)
            with np.load(guard(E19/f'64_{i}.npz')) as r:
                locations=r['pos'];out=r['ends']
            assert np.array_equal(count[heads[ix][active[ix]]].cumsum(),out)
            per_row=np.bincount(locations,minlength=n*4).reshape(n,4)
            q=per_row.sum(1)
            assert q.min()>=1 and q.sum()==d[i,15]
            assert np.array_equal(q,np.fromfile(guard(E19/f'64_{i}.i32'),'i4'))
            mask=((per_row>0)@np.array([1,2,4,8],'u1'))
            original=OLD/f'results/owners-001/raw/{i}.mask.u8'
            assert np.array_equal(mask,np.fromfile(guard(original),'u1'))
            u=np.count_nonzero(per_row)
            assert u==d[i,21] and found[ix].sum()==d[i,16]
            vectors+=u;wire+=int(width[mask].sum())*1024
            pages+=n;terms+=len(locations);hits+=int(found[ix].sum())
        assert hits==9735
        v=dict(rep=rep,hits=hits,terms=terms,pages=pages,vectors=vectors,
               unique_bytes=vectors*1024,page_bytes=pages*4096,span_bytes=wire,
               needed_qps=1.e12/vectors,limit_us_per_batch=vectors*1024/16e6)
        for path in ['full','span']:
            row=next(x for x in old if x['path']==path)
            z=np.load(E20/'timeline.npz')
            old_ms=z[row['key']+'_stat'][rep,0]
            assert abs(1024000./old_ms-float(row['qps'+str(rep)]))<1.e-6
            v[path+'_gbs']=vectors*1024/old_ms/1e6
            v[path+'_cut_us']=old_ms*1000/16-v['limit_us_per_batch']
        yield v
if __name__=='__main__':
    data=list(limits())
    w=csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    w.writeheader();w.writerows(data)
