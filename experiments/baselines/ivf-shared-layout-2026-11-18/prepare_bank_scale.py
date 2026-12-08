"""Remote CPU provenance selection only. No candidate generation or fitting."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,resource,hashlib,json,struct,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'t2i/bank_nested_scale_v1';assert not D.exists();D.mkdir()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(16*1024**2):h.update(b)
 return h.hexdigest()
start=time.monotonic();source=Path('/home/kec23008/docker-sys/OOD-ANNS/data/Text2Image10M/query.train.10M.fbin');public=source.with_name('query.10K.fbin');oldq=R/'t2i/train_queries.npz';oldtrace=R/'t2i/gpu_t2i_train_p256_r1024.npz';leave=R/'t2i/bank_leave1024_v1'
assert sha(oldq)=='ea3324a819dbf3110b6a191a659cbe472a81717f0c2f1e25ef05206fa87a92b3'
assert sha(oldtrace)=='e92f6ee15265f26b6422b2b202ffbbd782ada9fa12d08e8dbc65cd10f5c9f033'
assert sha(public)=='2a520db6f53400df11ccaa758893da6b22cabef9c17f27ac508ffc67d9160fa0'
freeze=json.loads((leave/'map_frozen.json').read_text());assert freeze['complete'] and freeze['map_sha256']=='2e3df4cee4b2a2a90152409f709591907f67b1457f8b106353fd46af100e7d67'
assert sha(leave/'manifest.json')==freeze['manifest_sha256'];lm=json.loads((leave/'manifest.json').read_text());fit=np.asarray(lm['traces']['fit31744']['row_indices'],dtype='<i8');hold=np.asarray(lm['traces']['holdout1024']['row_indices'],dtype='<i8')
assert len(fit)==31744 and not np.intersect1d(fit,hold).size
ordered=np.random.default_rng(20261126).permutation(fit)
np.savez(D/'nested_membership.npz',eligible_fit_rows=fit,shuffled_fit_rows=ordered,holdout_rows=hold,small1024=ordered[:1024],small8192=ordered[:8192])
z=np.load(oldq);ids=z['query_ids'];queries=z['queries'];assert len(ids)==32768 and len(np.unique(ids))==32768
assert struct.unpack('<II',source.open('rb').read(8))==(10000000,200);assert source.stat().st_size==8000000008
ss=source.stat();sourcehash=sha(source);print('SOURCE_HASHED',sourcehash,flush=True)
x=np.memmap(source,dtype='<f4',mode='r',offset=8,shape=(10000000,200));pub=np.memmap(public,dtype='<f4',mode='r',offset=8,shape=(10000,200))
exclude_ids=set(map(int,ids));old_content={q.tobytes() for q in queries};public_content={q.tobytes() for q in pub};accepted_content=set();selected=[];selectedq=[];counts=dict(excluded_source_id=0,excluded_old_content=0,excluded_public_content=0,excluded_new_duplicate=0,candidates_examined=0)
assert not old_content&public_content
order=np.random.default_rng(20261125).permutation(10000000)
for lo in range(0,len(order),131072):
 block=order[lo:lo+131072];sort=np.argsort(block);values=np.array(x[block[sort]],copy=True);inverse=np.argsort(sort);values=values[inverse]
 for sid,q in zip(block,values):
  counts['candidates_examined']+=1
  if int(sid) in exclude_ids:counts['excluded_source_id']+=1;continue
  key=q.tobytes()
  if key in old_content:counts['excluded_old_content']+=1;continue
  if key in public_content:counts['excluded_public_content']+=1;continue
  if key in accepted_content:counts['excluded_new_duplicate']+=1;continue
  accepted_content.add(key);selected.append(int(sid));selectedq.append(q.copy())
  if len(selected)==95232:break
 if len(selected)==95232:break
assert len(selected)==95232 and not set(selected)&exclude_ids and not accepted_content&old_content and not accepted_content&public_content
newqueries=np.asarray(selectedq,dtype='<f4');np.savez(D/'new_learn95232_queries.npz',queries=newqueries,query_ids=np.asarray(selected,dtype='<i8'))
assert source.stat().st_size==ss.st_size and source.stat().st_mtime_ns==ss.st_mtime_ns
result=dict(complete=True,phase='provenance_query_preparation_only',source_sha256=sha(__file__),pid=os.getpid(),source=dict(path=str(source),file_sha256=sourcehash,bytes=ss.st_size,mtime_ns=ss.st_mtime_ns,shape=[10000000,200]),public_sha256=sha(public),original_queries_sha256=sha(oldq),original_candidate_sha256=sha(oldtrace),leave_manifest_sha256=sha(leave/'manifest.json'),membership_sha256=sha(D/'nested_membership.npz'),new_query_file_sha256=sha(D/'new_learn95232_queries.npz'),new_source_ids_sha256=hashlib.sha256(np.asarray(selected,dtype='<i8').tobytes()).hexdigest(),seeds=dict(new_source_order=20261125,nested_old_order=20261126),counts=counts,new_queries=95232,large_total=126976,elapsed_s=time.monotonic()-start,peakRSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Original32768 IDs/content and public10k content excluded; reserved public7952 read ONLY for equality exclusion, never candidate generation/training/evaluation; no native extraction or bank fit yet')
(D/'preparation_manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
