import json,numpy as np,hashlib,platform
from pathlib import Path
P=Path(__file__).resolve().parent
D=np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');gt=D['gt']
def quality(a):
 r=np.array([len(set(x)&set(y))/10 for x,y in zip(a,gt)])
 return dict(recall=float(r.mean()),good_fraction=float(np.mean(r>=.9)))
raw=json.loads((P/'raw_results.json').read_text());pq=json.loads((P/'pq_results.json').read_text());out=dict(scope='Exploratory matched quality threshold >=0.99 mean recall and >=0.98 fraction with recall>=0.9. Managed serving allocations <=2 GiB; driver/context separately reported. HBF timings are conditional substitution models, not hardware measurements.',query_sha256=hashlib.sha256(D['queries'].tobytes()).hexdigest(),raw=[],quantized=[],comparison=[])
for B in [128,2048]:
 a=[r for r in raw if r['batch']==B and r['rep']>0]
 z=dict(batch=B,**quality(np.load(P/f'raw_B{B}_answers.npy')))
 for k in ['wall_ms','copy_ms','compute_endpoint_ms','read_bytes']:z[k]=float(np.mean([r[k] for r in a]))
 for k in ['peak_live','peak_device']:z[k]=max(r[k] for r in a)
 z['repeat_compute_means']=[float(np.mean([r['compute_endpoint_ms'] for r in a if r['rep']==rep])) for rep in [1,2,3]];out['raw'].append(z)
for B,probe in sorted({(r['batch'],r['probe']) for r in pq}):
 a=[r for r in pq if r['batch']==B and r['probe']==probe and r['rep']>0]
 if not a:continue
 z=dict(method='cuVS_PQ100_pool_FP16LUT_R128',batch=B,probe=probe,**quality(np.load(P/f'pq_B{B}_p{probe}_answers.npy')))
 for k in ['wall_ms','producer_ms','rerank_ms','cold_page_bytes']:z[k]=float(np.mean([r[k] for r in a]))
 z['peak_device']=max(r['device_used'] for r in a);out['quantized'].append(z)
for f in sorted(list((P/'rq_pool').glob('test32_b*/*.csv'))+list((P/'rq_cached_clean').glob('test32_b*/*.csv'))):
 if not f.with_suffix('.i64').exists():continue
 t=np.genfromtxt(f,delimiter=',',names=True)
 if t.size==0:continue
 aa=np.fromfile(f.with_suffix('.i64'),dtype='<i8').reshape(-1,10)
 z=dict(method='author_RaBitQ_'+f.parent.parent.name+'_'+f.parent.name,batch=int(f.stem.split('_B')[1]),probe=int(f.stem.split('_p')[1].split('_')[0]),**quality(aa),wall_ms=float(np.mean(t['wall_us'])/1000),producer_ms=float(np.mean(t['device_us'])/1000));out['quantized'].append(z)
for rawrow in out['raw']:
 B=rawrow['batch'];valid=[r for r in out['quantized'] if B%r['batch']==0 and r['recall']>=.99 and r['good_fraction']>=.98]
 best=min(valid,key=lambda r:r['producer_ms']/r['batch']);cq=best['producer_ms']*B/best['batch'];cd=rawrow['compute_endpoint_ms'];bytes=rawrow['read_bytes']
 z=dict(batch=B,optimistic_quantized_method=best['method'],quantized_internal_batch=best['batch'],optimistic_quantized_ms=cq,direct_noncopy_ms=cd,crossover_effective_GBs=None if cq<=cd else bytes/(cq-cd)/1e6,bandwidth_sweep=[])
 for bw in [25,50,64,100,192,256,512,1000,3000]:
  t=cd+bytes/(bw*1e6);z['bandwidth_sweep'].append(dict(effective_GBs=bw,conditional_direct_ms=t,optimistic_quantized_over_direct=cq/t))
 out['comparison'].append(z)
(P/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
