from pathlib import Path
import numpy as np,json
p=Path('/home/kexin/gpu-rabitq-causal-20261119');out={}
for f in p.glob('replay*.log'):
 groups={}
 for line in f.read_text().splitlines():
  if line.startswith('REPLAY '):
   _,b,m,r,t=line.split()
   if int(r)>=0:groups.setdefault(int(m),[]).append(float(t))
 out[f.stem]={m:float(np.median(v)) for m,v in groups.items()}
for b in [32,128,8]:
 paths=sorted((p/'phases').glob(f'{b}_*.meta'))
 for f in paths:
  nq,grid,block,smem,slots,sms,mode=map(int,f.read_text().split());r=np.fromfile(f.with_suffix('.rec'),dtype='uint64').reshape(grid,16);valid=r[:,0]>0;end=np.where(r[:,5]>0,r[:,5],r[:,1]);r0=r[valid];ee=end[valid]
  def group(mask):
   v=valid&mask
   if not v.any():return {}
   start=int(r[v,0].min());last=int(end[v].max());span=last-start
   return dict(blocks=int(v.sum()),span_us=span/1000,avg_active_blocks=float(np.sum(end[v]-r[v,0])/span),sms=int(len(set(r[v,8]))),candidates=int(r[v,11].sum()),median_block_us=float(np.median((end[v]-r[v,0])/1000)))
  prefix=np.arange(grid)<grid//64
  gd=dict(all=group(np.ones(grid,dtype=bool)),prefix=group(prefix),rest=group(~prefix))
  if mode in [1,3,5]:gd['boundary_gap_us']=(int(r[valid&~prefix,0].min())-int(end[valid&prefix].max()))/1000
  v=valid&(r[:,5]>0);gd['phase_block_us_medians']=[float(np.median((r[v,i+1]-r[v,i])/1000)) for i in range(5)]
  out[f.stem]=gd
 # verify frozen replay variants exactly match local output multiset per query (discard inf pads)
 modes={int(x.stem.split('_')[1]):x for x in paths}
 if all(m in modes for m in [2,3,4,5,6]):
  ref=None;checks={}
  for m in [2,3,4,5,6]:
   f=modes[m];d=np.fromfile(f.with_suffix('.dist'),dtype='float32').reshape(b,-1);ids=np.fromfile(f.with_suffix('.ids'),dtype='uint32').reshape(b,-1)
   sets=[sorted(zip(ids[i][np.isfinite(d[i])].tolist(),d[i][np.isfinite(d[i])].tolist())) for i in range(b)]
   if ref is None:ref=sets
   checks[m]=all(x==y for x,y in zip(ref,sets))
  out[f'fixed_work_output_equal_{b}']=checks
(p/'causal_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
