from pathlib import Path
import numpy as np,json
p=Path('/home/kexin/gpu-rabitq-causal-20261119');out={}
for b in [32,128]:
 f=p/f'replay_full{b}.log';groups={};calls=[];cur={}
 for l in f.read_text().splitlines():
  if l.startswith('REPLAY '):
   _,bb,m,r,t=l.split();m=int(m);r=int(r)
   if m==0 and r==-1:
    if cur:calls.append(cur)
    cur={}
   if r>=0:cur.setdefault(m,[]).append(float(t));groups.setdefault(m,[]).append(float(t))
 if cur:calls.append(cur)
 out[f'timing_{b}']={m:dict(mean_ms=float(np.mean(v)),median_ms=float(np.median(v)),call_medians=[float(np.median(c[m])) for c in calls]) for m,v in groups.items()}
 frames={}
 for f in sorted((p/'phases').glob(f'{b}_*.meta')):
  nq,grid,block,smem,slots,sms,mode=map(int,f.read_text().split());frame=int(f.stem.split('_')[2])//7
  r=np.fromfile(f.with_suffix('.rec'),dtype='uint64').reshape(grid,16);valid=r[:,0]>0;end=np.where(r[:,5]>0,r[:,5],r[:,1]);prefix=np.arange(grid)<grid//64
  def group(mask):
   v=valid&mask;span=int(end[v].max())-int(r[v,0].min())
   return dict(blocks=int(v.sum()),span_us=span/1000,avg_active_blocks=float(np.sum(end[v]-r[v,0])/span),sm_coverage=int(len(set(r[v,8]))),candidates=int(r[v,11].sum()))
  d=dict(all=group(np.ones(grid,dtype=bool)),prefix=group(prefix),rest=group(~prefix))
  if mode in [1,3,5]:d['boundary_gap_us']=(int(r[valid&~prefix,0].min())-int(end[valid&prefix].max()))/1000
  frames.setdefault(frame,{})[mode]=d
  vals=np.fromfile(f.with_suffix('.dist'),dtype='float32').reshape(b,-1);ids=np.fromfile(f.with_suffix('.ids'),dtype='uint32').reshape(b,-1)
  if mode in [2,3,4,5,6]:
   d['output_sets']=[sorted(zip(ids[i][np.isfinite(vals[i])].tolist(),vals[i][np.isfinite(vals[i])].tolist())) for i in range(b)]
 for frame,d in frames.items():
  ref=d[2]['output_sets']
  for m in [2,3,4,5,6]:
   d[m]['same_frozen_outputs']=d[m]['output_sets']==ref
  for m in [2,3,4,5,6]:del d[m]['output_sets']
 out[f'frames_{b}']=frames
 out[f'candidate_totals_{b}']={m:sum(f[m]['all']['candidates'] for f in frames.values()) for m in range(7)}
(p/'full_causal_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
