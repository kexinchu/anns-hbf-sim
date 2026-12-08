import socket,json,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
import numpy as np
P=Path(__file__).resolve().parent;gt=np.load(P/'gt.npz')['ids'][512:4608];out=[]
for name in ['native','page_L128','blockpq_L1024','blockpq_L2048']:
 f=P/f'test_{name}.json'
 if not f.exists():continue
 rr=json.loads(f.read_text())
 if len(rr)!=64:continue
 a=np.load(P/f'answers_{name}.npy');rc=np.array([len(set(x)&set(y))/10 for x,y in zip(a,gt)])
 row=dict(name=name,queries=len(a),batch=64,recall=float(rc.mean()),recall_ci95=[float(rc.mean()-1.96*rc.std(ddof=1)/np.sqrt(len(rc))),float(rc.mean()+1.96*rc.std(ddof=1)/np.sqrt(len(rc)))],pages_per_query=sum(x['miss_pages'] for x in rr)/4096,senses_per_query=sum(x['hbf_model']['senses'] for x in rr)/4096,bank_hits=sum(x['hbf_model']['bank_hits'] for x in rr),gpu_compute_ms_per_batch=float(np.mean([x.get('gpu_compute_ms',x.get('gpu_distance_ms',0))+x.get('gpu_gather_ms',0) for x in rr])),gpu_distance_ms_per_batch=float(np.mean([x.get('gpu_distance_ms',x.get('gpu_search_ms',0)+x.get('gpu_rerank_ms',0)) for x in rr])),cpu_fed_wall_ms_per_batch=float(np.mean([x['wall_ms'] for x in rr])),feed_ms_per_batch=float(np.mean([x['feed_ms'] for x in rr])),no_feed_wall_ms_per_batch=float(np.mean([x['without_feed_ms'] for x in rr])),hbf_service_ms_per_batch=float(np.mean([x['hbf_model']['service_ms'] for x in rr])),serial_gpu_hbf_model_ms_per_batch=float(np.mean([x['hbf_model']['phase_serial_gpu_io_ms'] for x in rr])),peak_charged_bytes=max(x['gpu_bytes']+x['charged_cpu_bytes'] for x in rr))
 if name!='native':
  row['search_rounds_per_query']=float(np.mean([r for x in rr for r in x['rounds']]))
  row['block_tasks_per_unique_wave_block']=sum(x['block_tasks'] for x in rr)/max(1,sum(x['unique_blocks_per_wave_sum'] for x in rr))
  row['distance_pairs_per_query']=sum(x['distance_pairs'] for x in rr)/4096
  vp=ap=unique=0
  for lo in range(512,4608,64):
   z=np.load(P/f'trace_{name}_{lo}.npz');pp=z['pages'];vp+=int((pp%11<7).sum());ap+=int((pp%11>=7).sum());unique+=len(np.unique(pp))
  row.update(vector_page_misses_per_query=vp/4096,adj_page_misses_per_query=ap/4096,unique_pages_per_query=unique/4096)
 out.append(row)
(P/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
files=[*P.glob('*.py'),*P.glob('*.cpp'),*P.glob('*.cu'),P/'queries.npy',P/'gt.npz',P/'order.u32',P/'inverse.u32']
hashes={str(f.name):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in files};(P/'sha256.json').write_text(json.dumps(hashes,indent=2))
