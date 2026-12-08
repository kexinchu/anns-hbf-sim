"""Single fixed-policy GPU extraction after exact original first-batch parity."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket,hashlib,json,time,subprocess
from pathlib import Path
import numpy as np,faiss
assert socket.gethostname().startswith('cloudsys02') and faiss.__version__=='1.14.1'
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'bank_nested_scale_native_v1';assert not (D/'native_manifest.json').exists()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
queryfile=D/'new_learn95232_queries.npz';prep=json.loads((D/'preparation_manifest.json').read_text());assert prep['complete'] and sha(queryfile)==prep['new_query_file_sha256']
index=R/'refine_inputs/ivf4096_pq40.faiss';oldq=R/'refine_inputs/train_queries.npz';oldtrace=R/'gpu_t2i_train_p256_r1024.npz'
assert sha(index)=='ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00'
assert sha(oldq)=='ea3324a819dbf3110b6a191a659cbe472a81717f0c2f1e25ef05206fa87a92b3'
assert sha(oldtrace)=='e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033'
busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip();assert not busy,'GPU job present; no concurrent production'
device=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.free,utilization.gpu','--format=csv']).decode()
manifest=dict(source_sha256=sha(__file__),index_sha256=sha(index),newquery_sha256=sha(queryfile),preparation_manifest_sha256=sha(D/'preparation_manifest.json'),original_queries_sha256=sha(oldq),original_trace_sha256=sha(oldtrace),faiss=faiss.__version__,device=device,gpu=0,batch=128,nprobe=256,R=1024,scratch_bytes=512*1024**2,host_threads=8,phase='frozen_before_parity_and_new_extraction')
(D/'native_manifest.json').write_text(json.dumps(manifest,indent=2));print('NATIVE_FROZEN',os.getpid(),flush=True)
faiss.omp_set_num_threads(8);cpu=faiss.read_index(str(index));assert cpu.metric_type==faiss.METRIC_INNER_PRODUCT
res=faiss.StandardGpuResources();res.setTempMemory(512*1024**2);gpu=faiss.index_cpu_to_gpu(res,0,cpu);gpu.nprobe=256
original=np.load(oldq);cached=np.load(oldtrace);s,i=gpu.search(np.ascontiguousarray(original['queries'][:128]),1024)
equalids=np.array_equal(i,cached['ids'][:128]);equalscores=np.array_equal(s.view('u4'),cached['scores'][:128].view('u4'))
parity=dict(complete=True,rows='originaltrain0:128',ids_exact_equal=equalids,score_bits_exact_equal=equalscores,actual_ids_sha256=hashlib.sha256(i.tobytes()).hexdigest(),actual_score_bits_sha256=hashlib.sha256(s.tobytes()).hexdigest())
np.savez(D/'parity_actual128.npz',ids=i,scores=s);(D/'parity.json').write_text(json.dumps(parity,indent=2));assert equalids and equalscores,'native parity failed; preserve actual output, do not change policy'
del original,cached
z=np.load(queryfile);q=z['queries'];assert q.shape==(95232,200) and z['query_ids'].shape==(95232,);assert len(q)%128==0
outids=np.empty((len(q),1024),dtype='<i8');outscores=np.empty((len(q),1024),dtype='<f4');search=0.;start=time.monotonic()
for lo in range(0,len(q),128):
 t=time.monotonic();s,i=gpu.search(np.ascontiguousarray(q[lo:lo+128]),1024);search+=time.monotonic()-t;outids[lo:lo+128]=i;outscores[lo:lo+128]=s
 if lo%8192==0:print('ROWS',lo,flush=True)
assert outids.min()>=0 and outids.max()<10000000
np.savez(D/'new_learn95232_candidates.npz',ids=outids,scores=outscores,query_ids=z['query_ids'])
assert sha(queryfile)==manifest['newquery_sha256'] and sha(index)==manifest['index_sha256'] and sha(__file__)==manifest['source_sha256']
summary=dict(complete=True,manifest_sha256=sha(D/'native_manifest.json'),parity_sha256=sha(D/'parity.json'),candidate_file_sha256=sha(D/'new_learn95232_candidates.npz'),query_file_sha256=sha(queryfile),queries=len(q),search_seconds=search,extraction_wall_seconds=time.monotonic()-start,scope='Only95232newlearn queries, fixed GPUbatch128 policy after exact original firstbatch parity; no reserved/holdout queries or quality evaluation')
(D/'native_complete.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
