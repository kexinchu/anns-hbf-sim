"""Check raw GPU evidence and print the local-device summary. No model fit."""
import csv,json,hashlib,statistics
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
P=[0]+json.loads((E/'configs/gpu.json').read_text())['prefix_bytes']
def load(rid,file):
    base=E/'results'/rid
    meta=json.loads((base/'run.json').read_text())
    assert meta['status']=='completed'
    for f,digest in meta['raw_sha256'].items():
        with open(f,'rb') as obj:assert hashlib.file_digest(obj,'sha256').hexdigest()==digest
    out={}
    with (base/'raw'/file).open() as inp:
        for r in csv.DictReader(inp):
            key=tuple(int(r[k]) for k in ('batch','seg','P','trial'))
            assert key not in out
            out[key]={k:float(v) for k,v in r.items()}
    assert len(out)==32*2*len(P)*3
    return out
cold=load('gpu-001','timing.csv');hot=load('gpu-hot-001','hot.csv')
raw=E/'results/gpu-001/raw'
old=next(E.parent.glob('E025_*/results/gpu-001/raw'))
orig=np.load(old/'trace.npz')
keys=np.load(raw/'keys.npy');cuts=np.load(raw/'cuts.npy')
assert np.array_equal(cuts,orig['cuts'])
assert np.array_equal(keys,np.broadcast_to(orig['keys'][:,0:1],keys.shape))
assert keys.shape==(32,len(P),3,64,10) and cuts[-1]==31143678
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
for part in np.split(keys[:,0,-1].astype('i4').reshape(-1,10),2):
    hits=(part[:,:,None]==truth[:,None,:10]).any(axis=-1).sum()
    assert hits==9735,hits
    print('hits',hits,'/ 10240')
base=np.memmap(old/'masks.u8','u1','r').reshape(6,-1)[0]
r0=np.memmap(old/'refs.u16','<u2','r').reshape(6,-1)[0]
assert np.bitwise_count(base).sum()==68008274
def batch(data,p,metric):
    return sum(statistics.median(data[b,j,p,t][metric] for t in range(3)) for b in range(32) for j in range(2))/32
print('P pages live_rows live_refs cold_bound_us hot_bound_us compact_us publish_us cold_score_us hot_distance_us')
for p in P:
    mask=np.memmap(raw/f'p{p}.u8','u1','r') if p else base
    refs=np.memmap(raw/f'r{p}.u16','<u2','r') if p else r0
    assert len(mask)==len(refs)==len(base)
    assert not (mask&~base).any() and not (refs>r0).any()
    for b in range(32):
        for j in (0,1):
            a=cuts[b]+524288*j;z=min(a+524288,cuts[b+1])
            pages=int(np.count_nonzero(mask[a:z]));card=int(refs[a:z].sum())
            for t in range(3):
                u=cold[b,j,p,t];v=hot[b,j,p,t]
                assert u['tiles']==v['tiles'] and u['refs']==v['refs']==card and u['pages']==pages
                assert abs(u['feedback_us']-u['bound_us']-u['compact_us']-u['publish_us'])<1e-7
                assert abs(u['score_us']-sum(u[k+'_us'] for k in ('distance','list','merge','release')))<1e-7
    metrics=((cold,'bound_us'),(hot,'bound_us'),(cold,'compact_us'),(cold,'publish_us'),(cold,'score_us'),(hot,'distance_us'))
    print(p,np.count_nonzero(mask),np.bitwise_count(mask).sum(),refs.sum(),*(round(batch(s,p,k),2) for s,k in metrics))
