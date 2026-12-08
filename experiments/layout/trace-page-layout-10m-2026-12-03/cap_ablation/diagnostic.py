import sys,json,time,hashlib
from pathlib import Path
import numpy as np
D=Path('/dev/shm/kec23008_cap_ablation_20261203');P=Path('/home/kec23008/trace-page-layout-10m-2026-12-03');sys.path.insert(0,str(P));from runner import Engine,summary
# Fixed diagnostic: highest training proposal support, not best held-out result.
o=json.loads((D/'reserved_summary.json').read_text());r=min([r for r in o['decisions'] if r['phase']=='reserved'],key=lambda r:r['rank']);assert r['rank']==0 and r['support']==18
z=np.load(P/'layout_train_paths.npz');perm=z['perm'].copy();inv=z['inv'].copy();a,b=r['a'],r['b'];ia,ib=int(inv[a]),int(inv[b]);perm[ia],perm[ib]=perm[ib],perm[ia];inv[a],inv[b]=inv[b],inv[a];assert np.array_equal(inv[perm],np.arange(len(inv),dtype='u4'))
np.savez(D/'layout_diagnostic_rank0.npz',perm=perm,inv=inv)
m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:m['N']];g=np.memmap(m['graph'],'u4',mode='r',shape=(m['N'],64));e=Engine(x,g);q=np.load(D/'eval_queries.npy');gt=np.load(D/'eval_gt.npz')['ids'];rows=[];selected={};t=time.monotonic();name='diagnostic_rank0'
for split,lo,hi in [('cal',0,2048),('test',2048,6144)]:
 for L in [48,64,80,96,112,128,160,192]:
  ans,stats,_,secs=e.run(q[lo:hi],(perm,inv,3),L=L,width=16,threads=4);np.savez(D/f'eval_{split}_{name}_L{L}.npz',answers=ans,stats=stats);row=dict(layout=name,split=split,L=L,**summary(ans,stats,gt[lo:hi],secs));rows.append(row);print(json.dumps(row),flush=True)
 if split=='cal':
  ok=[r for r in rows if r['split']=='cal' and r['recall']>=.95];selected[name]=min(ok,key=lambda r:r['pages'])['L'] if ok else None
out=dict(selection='highest training proposal support; rank0; no heldout outcome used',proposal=r,rows=rows,selected=selected,seconds=time.monotonic()-t,not_accepted_optimizer_layout=True)
(D/'diagnostic.json').write_text(json.dumps(out,indent=2));ev=json.loads((D/'evaluation.json').read_text());ev['rows']+=rows;ev['selected'].update(selected);(D/'evaluation_all.json').write_text(json.dumps(ev,indent=2))
