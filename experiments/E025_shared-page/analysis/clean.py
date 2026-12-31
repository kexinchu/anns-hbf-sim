"""Countercheck only intact nonzero-threshold batches. No repacking, no recosting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, json, sys, fcntl
import numpy as np

E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(next(E.parent.glob('E023_*/code'))))
from gate import compile_engine,call
lock=open('/tmp/anns-hbf-e025-cpu.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
def raw(r):
    p=E/'results'/r
    assert json.loads((p/'run.json').read_text())['status']=='completed'
    return p/'raw'
sim=raw('sim-001');gpu=raw('gpu-001');out=E/'analysis'
timeline=np.load(sim/'timeline.npz')
rows=list(csv.DictReader((sim/'grid.csv').open()))
z=np.load(gpu/'trace.npz')
cuts=z['cuts'];keys=z['keys'];modes=z['modes'].tolist()
tau=(keys[:,0,0,:,-1]>>32).astype('<u4').view('f4')
ok=(tau>0).all(axis=1)
assert np.where(~ok)[0].tolist()==[7,14,23,30]
assert (ok[:16]==ok[16:]).all()
answers=keys[:,0,2].astype('<i4').reshape(2,16,64,10)
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280].reshape(16,64,10)
hits=(answers[:,ok[:16],:,:,None]==truth[None,ok[:16],:,None,:]).any(-1).sum((1,2,3))
assert hits[0]==hits[1]
P=np.memmap(gpu/'old.pages.i32','<i4','r')
M=np.memmap(gpu/'masks.u8','u1','r').reshape(len(modes),-1)
V=np.memmap(gpu/'refs.u16','<u2','r').reshape(M.shape)
width=np.array([0]+[k.bit_length()-(k&-k).bit_length()+1 for k in range(1,16)],'u1')
points=[];files={}
with TemporaryDirectory() as d:
    engine=compile_engine(d)
    for k,m in enumerate(modes):
        row,=[r for r in rows if r['mode']==r['case']==m and r['ref_run']=='confirm-001']
        key=row['key'];logs=[];stats=[];meta=[];work=[];lat=[];used=0
        for rep in range(2):
            idx=np.where(ok[16*rep:16*(1+rep)])[0]+rep*16
            a=timeline[key+'_meta'][idx].copy()
            w=timeline[key+'_work'].reshape(32,2,6)[idx].reshape(-1,6).copy()
            a[:,3]=np.cumsum(np.r_[0,a[:-1,1:3].sum(1)])
            a[:,9]=2*np.arange(len(a))
            def cut(x):
                return np.concatenate([x[cuts[i]:cuts[i+1]] for i in idx])
            mask=cut(M[k]);live=mask!=0
            p=cut(P)[live];v=cut(V[k])[live].astype('i4')
            assert len(p)==a[:,1:3].sum()
            used+=int(np.bitwise_count(mask).sum())*1024
            log,st=call(engine,a,w,p,v,width[mask[live]])
            logs.append(log);stats.append(st);meta.append(a);work.append(w)
            lat.append([np.diff(log[log[:,0]==i][[0,1],[2,10]])[0] for i in a[:,0]])
        st=np.array(stats);ms=st[:,0].sum();lat=np.array(lat);n=64*lat.size
        assert n==1792 and max(lat.mean(1))<=10
        points.append(dict(mode=m,qps=n*1000/ms,mean_ms=lat.mean(),p99_ms=np.percentile(np.repeat(lat,64),99),
            useful_gbs=used/ms/1e6,wire_gbs=st[:,9].sum()*3000/ms,pages_q=st[:,8].sum()/n,
            recall=hits.sum()/(n*10),mean0=lat[0].mean(),mean1=lat[1].mean()))
        files.update({m:np.concatenate(logs),m+'_stat':st,m+'_meta':np.concatenate(meta),m+'_work':np.concatenate(work)})
        print(m,n,hits,points[-1]['qps'],flush=True)
with (out/'clean.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)
np.savez_compressed(out/'clean.npz',**files)
