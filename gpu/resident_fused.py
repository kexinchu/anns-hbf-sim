"""GPU-owned B2 traversal, exact step differential against frozen B1 artifacts."""
import argparse,json,pathlib,time,hashlib,os,subprocess
import numpy as np
import cupy as cp
from cuvs.neighbors import cagra
from cuvs_stream import resources_for
from cuda_clock import record_external
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--graph',required=True);p.add_argument('--reference',required=True);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--corrupt',action='store_true');p.add_argument('--profile',action='store_true');a=p.parse_args()
out=pathlib.Path(a.out);out.mkdir(exist_ok=False,parents=True)
uuid=os.environ['CUDA_VISIBLE_DEVICES'];assert uuid.startswith('GPU-')
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(line.split(',')[0].strip()==uuid for line in apps.splitlines()),'GPU occupied'
ref=pathlib.Path(a.reference);protocol=json.loads((ref/'protocol.json').read_text());qids=protocol['qids'][:2] if a.smoke else protocol['qids']
def vecs(path,dtype):
 r=np.memmap(path,dtype='int32',mode='r');d=int(r[0]);r=r.reshape(-1,d+1);assert np.all(r[:,0]==d);return np.ascontiguousarray(r[:,1:].view(dtype))
r=pathlib.Path(a.dataset);x=vecs(r/'sift_base.fvecs','float32');q=vecs(r/'sift_query.fvecs','float32');gt=vecs(r/'sift_groundtruth.ivecs','int32');g=np.load(a.graph)
assert x.shape==(1000000,128) and g.shape==(1000000,32)
assert hashlib.sha256(g.tobytes()).hexdigest()==protocol['graph_sha256']
protocol.update(schema='resident-b2-v1',gpu_uuid=uuid,qids=qids,stage_clock='CUDA globaltimer ns; instrumented diagnostic separate from primary E2E',diagnostic_cache='3 same-query warmup launches independently for plain and instrumented; warm-by-repetition, not guaranteed full-cache residency',memory_boundary='vector and adjacency payload loads; candidate flags/control/query loads remain in nonpayload stage',repeats=3)
if a.profile:protocol.update(custom_beams=[128],native_itopk=[128],repeats=1,diagnostic='Nsight separate run')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
s=cp.cuda.Stream(non_blocking=True);dx=cp.asarray(x);dg=cp.asarray(g);dq=cp.asarray(q[qids]);flags=cp.zeros(1000000,dtype='uint8');answer=cp.empty(10,dtype='uint32');trace=cp.zeros(64*650+1,dtype='int32');times=cp.zeros(65*5,dtype='uint64');cp.cuda.runtime.deviceSynchronize()
k=cp.RawKernel(pathlib.Path(__file__).with_suffix('.cu').read_text(),'search',options=('--fmad=false',));k.max_dynamic_shared_size_bytes=66048
handle=resources_for(s);idx=cagra.from_graph(dg,dx,resources=handle,metric='sqeuclidean');handle.sync()
ni=cp.empty((1,10),dtype='uint32');nd=cp.empty((1,10),dtype='float32')
def launch(qi,beam,diag=False):
 with s:
  flags.fill(0)
  if diag:trace.fill(0);times.fill(0)
  k((1,),(128,),(dx,dg,dq[qi],flags,answer,np.int32(beam),np.int32(diag),trace,times),shared_mem=66048)
def measured(qi,beam,diag=False):
 for _ in range(3):launch(qi,beam,diag)
 s.synchronize()
 b=cp.cuda.Event();e=cp.cuda.Event()
 with s:
  s.begin_capture();record_external(b,s);launch(qi,beam,diag);record_external(e,s);graph=s.end_capture();graph.launch(s)
 e.synchronize();return float(cp.cuda.get_elapsed_time(b,e)*1e6)
if a.corrupt:
 with s:dx[:,0]+=32
 s.synchronize()
rows=[]
for beam in protocol['custom_beams']:
 for w in range(3):launch(w%len(qids),beam)
 s.synchronize()
 for rep in range(protocol['repeats']):
  for qi,qid in enumerate(qids):
   if a.profile:cp.cuda.nvtx.RangePush(f'B_query_{qid}')
   start=time.perf_counter();launch(qi,beam);ids=answer.get(stream=s).tolist();elapsed=time.perf_counter()-start
   if a.profile:cp.cuda.nvtx.RangePop()
   expected=json.loads((ref/f'B-{beam}-{qid}.json').read_text());assert ids==expected['answer'],('answer mismatch',beam,qid)
   rows.append(dict(path='B2',setting=beam,query_id=qid,repeat=rep,e2e_ns=elapsed*1e9,recall=len(set(ids)&set(gt[qid,:10]))/10))
 for qi,qid in ([] if a.profile else enumerate(qids)):
  plain_gpu=measured(qi,beam);diag_gpu=measured(qi,beam,True);tr=trace.get();tt=times.get().reshape(65,5);steps=[]
  for row in tr[:64*650].reshape(64,650)[:tr[-1]]:
   nf,n,nb=map(int,row[:3]);steps.append(dict(frontier=row[4:4+nf].tolist(),new=row[8:8+n].tolist(),beam=row[136:136+nb].tolist(),distances=row[392:392+nb].tolist()))
  expected=json.loads((ref/f'B-{beam}-{qid}.json').read_text());assert steps==expected['steps'],('step mismatch',beam,qid)
  (out/f'B2-{beam}-{qid}.json').write_text(json.dumps(dict(answer=answer.get().tolist(),steps=steps,stage_ns=tt.tolist(),plain_gpu_ns=plain_gpu,diagnostic_gpu_ns=diag_gpu)))
 print('B2',beam,'PASS',flush=True)
# Native is rerun on this same GPU, graph, query set and end-to-end boundary.
for setting in protocol['native_itopk']:
 params=cagra.SearchParams(itopk_size=setting)
 def native(qi):cagra.search(params,idx,dq[qi:qi+1],10,neighbors=ni,distances=nd,resources=handle)
 for _ in range(3):native(0);handle.sync()
 for rep in range(protocol['repeats']):
  for qi,qid in enumerate(qids):
   if a.profile:cp.cuda.nvtx.RangePush(f'A_query_{qid}')
   start=time.perf_counter();native(qi);handle.sync();ids=ni.get().ravel().tolist();elapsed=time.perf_counter()-start
   if a.profile:cp.cuda.nvtx.RangePop()
   rows.append(dict(path='A',setting=setting,query_id=qid,repeat=rep,e2e_ns=elapsed*1e9,recall=len(set(ids)&set(gt[qid,:10]))/10))
print('A PASS',flush=True)
(out/'samples.json').write_text(json.dumps(rows));summary=[]
for path,settings in [('B2',protocol['custom_beams']),('A',protocol['native_itopk'])]:
 for setting in settings:
  rr=[v for v in rows if v['path']==path and v['setting']==setting];summary.append(dict(path=path,setting=setting,recall=float(np.mean([v['recall'] for v in rr])),e2e_mean_ns=float(np.mean([v['e2e_ns'] for v in rr]))))
(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'PASS').write_text('All B2 answers and complete steps equal frozen B1.\n')
