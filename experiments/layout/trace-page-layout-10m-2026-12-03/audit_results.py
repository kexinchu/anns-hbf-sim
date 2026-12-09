"""Independent FP64 GT audit and paired uncertainty for the completed screen."""
import os,json,hashlib,time,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
meta=json.loads((P/'inputs.json').read_text());N=meta['N'];D=meta['D']
if '--analysis-only' in sys.argv:
 gtcheck=json.loads((P/'independent_gt.json').read_text());assert gtcheck['pass_']
 gpu=np.load(P/'gt.npz')
else:
 base=np.memmap(meta['base'],dtype='f4',mode='r',shape=(25_000_000,D))[:N]
 allq=np.concatenate([np.load(P/'validation.npy'),np.load(P/'test.npy')])
 chosen=np.array([0,511,512,2559]);q=allq[chosen].astype('f8');bestd=np.full((len(q),10),-np.inf);besti=np.full((len(q),10),-1,'i8')
 t=time.monotonic();h=hashlib.sha256()
 for lo in range(0,N,100000):
  chunk=np.asarray(base[lo:lo+100000]);h.update(chunk.tobytes());scores=q@chunk.astype('f8').T
  pick=np.argpartition(-scores,9,axis=1)[:,:10];d=np.take_along_axis(scores,pick,1)
  ids=np.concatenate([besti,pick+lo],1);ds=np.concatenate([bestd,d],1)
  order=np.argsort(-ds,axis=1,kind='stable')[:,:10];besti=np.take_along_axis(ids,order,1);bestd=np.take_along_axis(ds,order,1)
 gpu=np.load(P/'gt.npz');overlap=[len(set(a)&set(b)) for a,b in zip(besti,gpu['ids'][chosen])]
 gtcheck=dict(queries=chosen.tolist(),FP64_vs_GPU_top10_overlap=overlap,base_first10M_sha256=h.hexdigest(),seconds=time.monotonic()-t,method='independent numpy FP64 exhaustive IP; chunks100k; no Faiss',pass_=all(x==10 for x in overlap))
 (P/'independent_gt.json').write_text(json.dumps(gtcheck,indent=2));assert gtcheck['pass_']
if not (P/'final.json').exists():
 print('GT_AUDIT_PASS; search not finished');raise SystemExit
final=json.loads((P/'final.json').read_text());gt=gpu['ids'][512:];rng=np.random.default_rng(20261203)
def ci(values):
 means=[]
 for _ in range(20):means.extend(values[rng.integers(0,len(values),(250,len(values)))].mean(1))
 return dict(mean=float(values.mean()),ci95=np.quantile(means,[.025,.975]).tolist())
def recalls(ans):return np.array([len(set(a)&set(b))/10 for a,b in zip(ans,gt)])
points={};datasets={}
for row in final['test']:
 name=row['layout'];L=row['L'];z=np.load(P/f'test_{name}_L{L}.npz');s=z['stats'];r=recalls(z['answers']);datasets[(name,L)]=(s,r)
 points[f'{name}_L{L}']=dict(recall=ci(r),pages=ci(s[:,0]),rounds=ci(s[:,1]),scored=ci(s[:,2]),page_mate_scored=ci(s[:,3]),expanded=ci(s[:,4]))
comparisons={}
for control in ('original','graph_bnp'):
 la=final['selection']['train_paths'];lb=final['selection'][control]
 if la is None or lb is None:continue
 a,ra=datasets[('train_paths',la)];b,rb=datasets[(control,lb)]
 comparisons[control]=dict(candidate_L=la,control_L=lb,recall_difference=ci(ra-rb),pages_difference=ci(a[:,0]-b[:,0]),rounds_difference=ci(a[:,1]-b[:,1]),scored_difference=ci(a[:,2]-b[:,2]),extra_scored_difference=ci(a[:,3]-b[:,3]),pages_reduction=1-float(a[:,0].mean()/b[:,0].mean()),rounds_reduction=1-float(a[:,1].mean()/b[:,1].mean()),fraction_queries_fewer_pages=float((a[:,0]<b[:,0]).mean()),fraction_queries_more_pages=float((a[:,0]>b[:,0]).mean()),fraction_queries_fewer_rounds=float((a[:,1]<b[:,1]).mean()),fraction_queries_more_rounds=float((a[:,1]>b[:,1]).mean()))
out=dict(points=points,paired_train_vs_control=comparisons,uncertainty='5000 paired query bootstrap resamples, fixed trained layout, not training-seed or run-to-run uncertainty',gt_audit=gtcheck)
(P/'analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(comparisons,indent=2))
