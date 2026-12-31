"""Recheck archived BANG answers and issue order. Serial application prices at B4."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
out=Path(sys.argv[1])
e=Path('experiments/E046_motivation-sg3/results')
ref=Path('experiments/E050_serial-sharing/results/bang-online-001/raw/traces/bang_b4_L1.npz')
assert sha(ref)==json.loads((ref.parents[2]/'run.json').read_text())['raw_sha256'][str(ref)]
anchor=dict(np.load(ref))
gt=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
inputs={}
for sub,rep in [('bang-001',3),('bang-gap-001',0)]:
    pinned=json.loads((e/sub/'run.json').read_text())['raw_sha256']
    for f in sorted((e/sub/'raw/traces').glob(f'bang_pq*_l*_r{rep}.npz')):
        if sub=='bang-001' and '_l076_' in f.name and 'pq128' in f.name:continue
        assert sha(f)==pinned[str(f)]
        z=dict(np.load(f));cfg=str(z['config']);m=json.loads(z['sources_sha256'].item())
        def get(t):
            fn=next(k for k in m if k.endswith('.'+t))
            assert sha(fn)==m[fn]
            return fn
        ids=np.fromfile(get('ids'),'<u8').reshape(1024,10)
        assert ids.max()<30_000_000 and np.all(np.diff(np.sort(ids),axis=1)>0)
        hits=(gt[:,:,None]==ids[:,None,:]).any(2).sum(1)
        assert hits.sum()/10240==float(z['recall'])
        meta=json.load(open(get('summary.json')))
        assert meta['gt_sha256']==hashlib.sha256(gt.tobytes()).hexdigest()
        waves=np.fromfile(get('cuts'),'<i8').reshape(-1,7)
        spans=np.fromfile(get('spans'),'<i8').reshape(256,2)
        batch=np.searchsorted(spans[:,1],waves[:,0],side='right')
        pages=np.sort(waves[:,3:]//3,axis=1)
        _,idx=np.unique(np.where(pages>=0,batch[:,None]*10000000+pages,-1),return_index=True)
        keep=np.zeros(pages.shape,bool);keep.flat[idx]=True;keep &= pages>=0
        count=keep.sum(1); active=count>0
        assert np.array_equal(z['pages'],pages[keep]) and np.array_equal(z['batch'],batch[active])
        assert np.array_equal(np.diff(z['cuts']),count[active])
        expected=((spans[:,1]-spans[:,0]).sum()-(waves[:,2]-waves[:,1]).sum())/1000
        assert abs(expected-z['base_us'].sum()-z['overlap_us'].sum())<1e-5
        # Small 4-CTA search grids retain 1x E047 kernel scaling. Use the
        # observed local non-fixture work and a constant calibrated residual
        # per wave (including gaps between measured search and H200 at L77).
        inputs[cfg]=(f,z,ids,hits,meta['observed_gpu_used_bytes'])
ref46=inputs['PQ128,L=77'][1]
for key in ['cuts','batch','pages']:assert np.array_equal(ref46[key],anchor[key])
plan=anchor['planner_us'].mean()
def total(z):return z['base_us'].sum()+z['overlap_us'].sum()
residual=(anchor['pre_us'].sum()+anchor['post_us'].sum()-anchor['planner_us'].sum()-total(ref46))/len(ref46['batch'])
print('L77 wave residual, planner',residual,plan,flush=True)
for cfg,(f,z,ids,hits,mem) in inputs.items():
    width,limit=map(int,cfg[2:].split(',L='))
    n=np.diff(z['cuts']);b=z['batch']
    c=np.bincount(b)
    # Under W1 a split inside the same batch cannot benefit any other work.
    pre=z['base_us'][b]/c[b]+plan+residual
    post=z['overlap_us']
    assert pre.min()>0
    if cfg=='PQ128,L=77':
        assert abs((pre+post).sum()-(anchor['pre_us']+anchor['post_us']).sum())<1e-5
        pre,post=anchor['pre_us'],anchor['post_us']
    # Reserve the VRAM measured for this search shape, additional LUT,
    # online planner and all per-batch received pages + round descriptors.
    shared=max(mem,int(anchor['shared_bytes'])+(width-128)*30000000)
    peak=int(np.bincount(b,weights=n).max())
    private=max(int(anchor['private_bytes']),peak*4096+2**20)
    name=f'bang_pq{width}_l{limit:03}'
    np.savez(out/(name+'.npz'),method='bang',config=cfg,recall=z['recall'],shared_bytes=shared,private_bytes=private,
             source_trace=str(f),source_sha=sha(f),batch=b,cuts=z['cuts'],pre_us=pre,post_us=post,answers=ids,hits=hits,
             measured_local_us=total(z),planner_us=plan,correction_us=residual,reference=str(ref),reference_sha=sha(ref))
    print(name,hits.sum(),n.sum(),(pre+post).sum(),flush=True)
assert len(inputs)==35
