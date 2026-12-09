"""Reconstruct already frozen queries from public crop, remote only, no search."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,resource,hashlib,json,struct,time
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys02')
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18')
D=R/'bank_nested_scale_native_v1';C=R/'bank_scale_official_crop_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(16*1024**2):h.update(b)
 return h.hexdigest()
prep=json.loads((D/'preparation_manifest.json').read_text())
source=C/'query.train.10M.fbin';public=C/'query.10K.fbin';oldq=R/'refine_inputs/train_queries.npz'
assert sha(source)==prep['source']['file_sha256']
assert sha(public)==prep['public_sha256'] and sha(oldq)==prep['original_queries_sha256']
assert struct.unpack('<II',source.open('rb').read(8))==(10000000,200)
z=np.load(oldq);ids=z['query_ids'];queries=z['queries']
x=np.memmap(source,dtype='<f4',mode='r',offset=8,shape=(10000000,200))
assert np.array_equal(np.asarray(x[ids]).view('u4'),queries.view('u4'))
pub=np.memmap(public,dtype='<f4',mode='r',offset=8,shape=(10000,200))
exclude_ids=set(map(int,ids));old_content={q.tobytes() for q in queries};public_content={q.tobytes() for q in pub}
accepted_content=set();selected=[];selectedq=[]
counts=dict(excluded_source_id=0,excluded_old_content=0,excluded_public_content=0,excluded_new_duplicate=0,candidates_examined=0)
order=np.random.default_rng(20261125).permutation(10000000)
for lo in range(0,len(order),131072):
 block=order[lo:lo+131072];sort=np.argsort(block);values=np.array(x[block[sort]],copy=True);values=values[np.argsort(sort)]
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
assert len(selected)==95232 and counts==prep['counts']
selected=np.asarray(selected,dtype='<i8');assert hashlib.sha256(selected.tobytes()).hexdigest()==prep['new_source_ids_sha256']
out=D/'new_learn95232_queries.npz';assert not out.exists()
np.savez(out,queries=np.asarray(selectedq,dtype='<f4'),query_ids=selected)
actual=sha(out)
r=dict(complete=actual==prep['new_query_file_sha256'],source_sha256=sha(__file__),expected_query_file_sha256=prep['new_query_file_sha256'],actual_query_file_sha256=actual,counts=counts,scope='Exact frozen selection rebuilt from hash-identical public crops; no candidate generation')
(D/'rebuild_audit.json').write_text(json.dumps(r,indent=2));assert r['complete'],'Preserve mismatch; do not relax file equality'
print(json.dumps(r),flush=True)
