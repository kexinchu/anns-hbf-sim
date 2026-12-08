"""Local arm64 CPU measurements, never labeled as GPU/HBM or device E2E."""
from pathlib import Path
import ctypes as C
import gzip,json,hashlib,platform,subprocess,argparse,time
import numpy as np
R=Path(__file__).resolve().parent;D=R.parent/'hnsw-layout-generalization/data'
lib=C.CDLL(str(R/'libnative_score.dylib'))
lib.set_native_qos.restype=C.c_int
QOS_STATUS=lib.set_native_qos()
ptr=C.c_void_p
lib.score_all.argtypes=[C.c_int,C.c_int,ptr,ptr,ptr,ptr,ptr,ptr,C.c_int,ptr,ptr,ptr,ptr,ptr,ptr,C.c_int,ptr,ptr,ptr,ptr,ptr,C.c_int]
lib.graph_all.argtypes=[ptr,ptr,C.c_int,C.c_int,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr]
lib.timer_overhead.argtypes=[C.c_int];lib.timer_overhead.restype=C.c_double
lib.set_flush_mb.argtypes=[C.c_int]
def address(a):return a.ctypes.data_as(ptr)
def pack(groups,dtype):
 offsets=np.zeros(len(groups)+1,np.int64);offsets[1:]=np.cumsum([len(g) for g in groups]);ids=np.asarray([x for g in groups for x in g],dtype=dtype)
 return offsets,ids
class Inputs:
 def __init__(self,split,limit=None):
  with gzip.open(R/f'{split}_causal.json.gz','rt') as f:rows=json.load(f)
  self.rows=rows[:limit];self.q=np.ascontiguousarray(np.load(R/f'{split}_queries.npy')[:limit],np.float32)
  self.qoff=np.array([0]+list(np.cumsum([len(x['demands']) for x in self.rows])),np.int64)
  self.foff,self.fids=pack([w for x in self.rows for w in x['frontier_nodes']],np.int32)
  self.koff,self.kids=pack([w for x in self.rows for w in x['queue']],np.int32)
  self.kscores=np.asarray([v for x in self.rows for wave in x['queue_scores'] for v in wave],np.float32)
  self.parents=np.asarray([v for x in self.rows for v in x['parents']],np.int32)
  self.nq=len(self.rows);self.nw=int(self.qoff[-1])
 def scores(self,model,topk=4,flush_mb=0,instrument=True):
  d=int(''.join(filter(str.isdigit,model)));kind=(3 if model.endswith('t') else (2 if model.endswith('c') else 0)) if model.startswith('pq') else 1;asset=model[:-1] if model.endswith(('c','t')) else model
  codes=np.ascontiguousarray(np.load(R/f'codes_{asset}.npy'))
  mat=np.ascontiguousarray(np.load(R/f'centroids_{asset}.npy' if kind!=1 else R/f'basis_{asset}.npy'),np.float32)
  scales=(np.ones(d,np.float32) if kind==0 else np.ascontiguousarray(np.load(R/f'residual_energy_{asset}.npy'),np.float32)) if kind!=1 else np.ascontiguousarray(np.load(R/f'scales_{model}.npy'),np.float32)
  mean=np.zeros(128,np.float32) if kind!=1 else np.ascontiguousarray(np.load(R/'mean_pca.npy'),np.float32)
  coeff=np.ascontiguousarray(np.load(R/f'query_calibration_{asset}.npy'),np.float32) if kind==3 else np.array([1,1,0],np.float32)
  out=np.full((self.nw,topk),-1,np.int32);prep=np.zeros(self.nq);stage=np.zeros(self.nw);query=np.zeros(self.nq);score=np.zeros(self.nw)
  lib.set_flush_mb(flush_mb)
  lib.score_all(kind,d,address(codes),address(mat),address(scales),address(mean),address(coeff),address(self.q),self.nq,address(self.qoff),address(self.foff),address(self.fids),address(self.koff),address(self.kids),address(self.kscores),topk,address(out),address(prep),address(stage),address(query),address(score),int(instrument))
  return dict(parent_ids=out,prep_us=prep,stage_us=stage,query_us=query,score_us=score)
 def graph(self,selected=None,topk=8,flush_mb=0):
  if selected is None:groups=[w[:topk] for x in self.rows for w in x['queue']]
  else:groups=[list(map(int,w[:topk][w[:topk]>=0])) for w in selected]
  poff,pids=pack(groups,np.int32)
  adj=np.ascontiguousarray(np.load(D/'adjacency.npy'),np.int32);upper=np.ascontiguousarray(np.load(D/'upper_node_mask.npy'),np.uint8)
  pages=np.ascontiguousarray(np.load(R.parent/'hnsw-layout-diagnosis/objective_long_0.npy'),np.int32)
  stage=np.zeros(self.nw);checksum=C.c_uint64()
  lib.set_flush_mb(flush_mb)
  lib.graph_all(address(adj),address(upper),len(upper),self.nq,address(self.qoff),address(self.foff),address(self.fids),address(self.parents),address(poff),address(pids),address(pages),address(stage),C.cast(C.byref(checksum),ptr))
  return stage,int(checksum.value)

def stats(x):return {'mean':float(np.mean(x)),'median':float(np.median(x)),'p95':float(np.quantile(x,.95)),'p99':float(np.quantile(x,.99))}
def summary(run,inputs):
 sums=np.array([run['stage_us'][a:b].sum() for a,b in zip(inputs.qoff[:-1],inputs.qoff[1:])])
 return {'prep_us':stats(run['prep_us']),'stage_score_select_us':stats(run['stage_us']),'stage_score_only_us':stats(run['score_us']),'query_instrumented_us':stats(run['query_us']),'query_sum_scoring_us':stats(sums+run['prep_us'])}
def validate_numpy(inputs,model,out):
 d=int(''.join(filter(str.isdigit,model)));asset=model[:-1] if model.endswith(('c','t')) else model;codes=np.load(R/f'codes_{asset}.npy');bad=0;count=0
 mat=np.load(R/f'centroids_{asset}.npy' if model.startswith('pq') else R/f'basis_{asset}.npy')
 scales=None if model.startswith('pq') else np.load(R/f'scales_{model}.npy');mean=None if scales is None else np.load(R/'mean_pca.npy')
 for qi in range(min(inputs.nq,4)):
  q=inputs.q[qi]
  if scales is None:
   lut=np.sum((q.reshape(d,1,-1)-mat)**2,axis=2)
   if model.endswith('c'):lut+=np.load(R/f'residual_energy_{asset}.npy')
   if model.endswith('t'):
    coeff=np.load(R/f'query_calibration_{asset}.npy');lut=coeff[0]*lut+coeff[1]*np.load(R/f'residual_energy_{asset}.npy')+coeff[2]/d
  else:qp=mat@(q-mean)
  for w in range(inputs.qoff[qi],inputs.qoff[qi+1]):
   ids=np.r_[inputs.kids[inputs.koff[w]:inputs.koff[w+1]],inputs.fids[inputs.foff[w]:inputs.foff[w+1]]]
   if not len(ids):continue
   scores=np.sum(lut[np.arange(d)[None,:],codes[ids]],axis=1) if scales is None else np.sum((codes[ids]*scales-qp)**2,axis=1)
   if model.endswith(('c','t')):scores[:inputs.koff[w+1]-inputs.koff[w]]=inputs.kscores[inputs.koff[w]:inputs.koff[w+1]]
   expect=ids[np.lexsort((ids,scores))][:out.shape[1]];observed=out[w,:len(expect)]
   bad+=not np.array_equal(expect,observed);count+=1
 return {'waves_checked':count,'exact_topk_disagreements':bad,'note':'float32 reduction roundoff can affect exactly tied distances; native outputs drive scoring benchmark'}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--split',default='validation');ap.add_argument('--models',nargs='+',default=['pq4','pq8','pq16','pca4','pca8','pca16']);ap.add_argument('--limit',type=int);ap.add_argument('--refresh-common-graph',action='store_true');args=ap.parse_args()
 data=Inputs(args.split,args.limit);clock=lib.timer_overhead(100000)
 output={'scope':'measured local arm64 native CPU, not GPU/HBM latency; fixed actual query traces against full1M code arrays','platform':platform.platform(),'compiler':'Apple clang15 -O3 -std=c++17; no fast-math','thread_qos':'QOS_CLASS_USER_INITIATED','qos_return_code':QOS_STATUS,'query_count':data.nq,'wave_count':data.nw,'clock_pair_median_us':clock,'cache_pollution_bytes':64*1024*1024,'source_sha256':hashlib.sha256((R/'native_score.cpp').read_bytes()).hexdigest(),'models':{}}
 previous_path=R/f'native_benchmark_{args.split}.json'
 if previous_path.exists():
  previous=json.loads(previous_path.read_text());output['models']=previous.get('models',{});output['ordinary_graph_control']=previous.get('ordinary_graph_control',{})
  for z in output['models'].values():z.setdefault('source_sha256',previous.get('source_sha256'))
 if args.refresh_common_graph:output['ordinary_graph_control']={}
 # First loaded pass, then repeated warm pass and cache-polluted pass.
 for model in args.models:
  first=data.scores(model);warm=[data.scores(model) for _ in range(3)];cold=data.scores(model,flush_mb=64)
  assert all(np.array_equal(first['parent_ids'],x['parent_ids']) for x in [*warm,cold])
  noinst_runs=[data.scores(model,instrument=False) for _ in range(5)];noinst=dict(noinst_runs[0]);noinst['query_us']=np.median(np.stack([x['query_us'] for x in noinst_runs]),axis=0);cold_noinst=data.scores(model,flush_mb=64,instrument=False)
  warm_stage=np.median(np.stack([x['stage_us'] for x in warm]),axis=0);warm_prep=np.median(np.stack([x['prep_us'] for x in warm]),axis=0)
  # Clock-corrected per-wave costs. Raw arrays are also retained, alongside a
  # separate uninstrumented total that does not include per-wave clock calls.
  stage_corrected=np.maximum(0,warm_stage-2*clock);cold_corrected=np.maximum(0,cold['stage_us']-2*clock)
  np.savez_compressed(R/f'native_{args.split}_{model}.npz',parent_ids=first['parent_ids'],query_offsets=data.qoff,
   prep_us=warm_prep,stage_us=stage_corrected,raw_stage_us=warm_stage,cold_prep_us=cold['prep_us'],cold_stage_us=cold_corrected,
   raw_cold_stage_us=cold['stage_us'],uninstrumented_query_us=noinst['query_us'],cold_uninstrumented_query_us=cold_noinst['query_us'])
  item={'source_sha256':output['source_sha256'],'first_pass':summary(first,data),'warm_median_of3':summary(dict(warm[1],stage_us=warm_stage,prep_us=warm_prep),data),
   'cache_polluted':summary(cold,data),'uninstrumented_query_us':stats(noinst['query_us']),'cold_uninstrumented_query_us':stats(cold_noinst['query_us']),
   'numpy_validation':validate_numpy(data,model,first['parent_ids']),'graph_control':{}}
  for k in [1,2,4]:
   g,checksum=data.graph(first['parent_ids'],k);gc,_=data.graph(first['parent_ids'],k,flush_mb=64)
   np.savez_compressed(R/f'native_graph_{args.split}_{model}_k{k}.npz',stage_us=np.maximum(0,g-clock),cold_stage_us=np.maximum(0,gc-clock),query_offsets=data.qoff)
   item['graph_control'][str(k)]={'warm_us':stats(g),'cache_polluted_us':stats(gc),'checksum':checksum,'description':'actual graph row loads, shared visited/upper filter, page-map gather, sort/dedup; shared visited maintenance outside timer'}
  output['models'][model]=item
  (R/f'native_benchmark_{args.split}.json').write_text(json.dumps(output,indent=2))
  print(model,'prep',item['warm_median_of3']['prep_us']['mean'],'stage',item['warm_median_of3']['stage_score_select_us']['mean'],'query_uninst',item['uninstrumented_query_us']['mean'],flush=True)
 for k in [1,2,4,8]:
  if str(k) in output.get('ordinary_graph_control',{}):continue
  g,checksum=data.graph(topk=k);gc,_=data.graph(topk=k,flush_mb=64)
  np.savez_compressed(R/f'native_graph_{args.split}_ordinary_k{k}.npz',stage_us=np.maximum(0,g-clock),cold_stage_us=np.maximum(0,gc-clock),query_offsets=data.qoff)
  output.setdefault('ordinary_graph_control',{})[str(k)]={'warm_us':stats(g),'cache_polluted_us':stats(gc),'checksum':checksum}
 (R/f'native_benchmark_{args.split}.json').write_text(json.dumps(output,indent=2))
