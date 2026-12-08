"""Prespecified recall-curve extension: width4 L ratios 7/8 and 9/8, no latency selection."""
import json,sys
import numpy as np
from trace_io import P,Exporter
sys.path.insert(0,str(P.parent));from runner import Engine,summary
m=json.loads((P.parent/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:m['N']];g=np.memmap(m['graph'],'u4',mode='r',shape=(m['N'],64));e=Engine(x,g);ex=Exporter(x,g)
qs=np.load(P.parent/'followup/queries.npy')[4096:];gt=np.load(P.parent/'followup/gt.npz')['ids'][4096:];chosen=np.load(P/'data/sample_qids.npy')[:8];sel=json.loads((P/'data/selection.json').read_text())['selected'];rows=[]
for mode in 'ABC':
 s=sel[f'{mode}_w4'];z=np.load(P.parent/f"layout_{s['layout']}.npz");layout=(z['perm'],z['inv'],3)
 for label,ratio in [('lo',.875),('hi',1.125)]:
  L=round(s['L']*ratio);tag=f'{mode}_w4_{label}';a,st,_,elapsed=e.run(qs,layout,L=L,width=4,extra=s['extra'],threads=4);np.savez(P/'data'/f'test_{tag}.npz',answers=a,stats=st);folder=P/'data'/tag;folder.mkdir(exist_ok=True)
  for j,qi in enumerate(chosen):
   aa,ss=ex.run(qs[qi],layout,L,4,s['extra'],folder/f'{j:04}.bin');assert np.array_equal(aa,a[qi]) and np.array_equal(ss,st[qi])
  (P/'data'/f'{tag}.list').write_text(''.join(str(folder/f'{j:04}.bin')+'\n' for j in range(8)))
  rows.append(dict(tag=tag,anchor_L=s['L'],anchor_cal_recall=s['cal_recall'],**{**{k:v for k,v in s.items() if k!='cal_recall'},'L':L},**summary(a,st,gt,elapsed)));print(rows[-1],flush=True)
(P/'data/curves.json').write_text(json.dumps(rows,indent=2))
