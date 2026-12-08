"""Remote-only fixed membership assembly; no fitting, evaluation, or selection."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import socket,hashlib,json,resource
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys01')
resource.setrlimit(resource.RLIMIT_AS,(16*1024**3,16*1024**3))
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=R/'t2i/bank_nested_scale_v1';D=P/'assembled';assert not D.exists()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(16*1024**2):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
prep=json.loads((P/'preparation_manifest.json').read_text());native=json.loads((P/'native_complete.json').read_text());parity=json.loads((P/'parity.json').read_text())
selfhash=sha(__file__);policy=json.loads((P/'native_manifest.json').read_text())
assert prep['complete'] and native['complete'] and parity['ids_exact_equal'] and parity['score_bits_exact_equal']
assert sha(P/'native_manifest.json')==native['manifest_sha256'] and sha(P/'parity.json')==native['parity_sha256']
assert policy['preparation_manifest_sha256']==sha(P/'preparation_manifest.json')
assert policy['newquery_sha256']==prep['new_query_file_sha256']==native['query_file_sha256']
assert policy['index_sha256']=='ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00'
assert policy['faiss']=='1.14.1' and policy['batch']==128 and policy['nprobe']==256 and policy['R']==1024 and policy['gpu']==0 and policy['scratch_bytes']==512*1024**2 and policy['host_threads']==8
assert policy['original_queries_sha256']==prep['original_queries_sha256'] and policy['original_trace_sha256']==prep['original_candidate_sha256']
assert sha(P/'new_learn95232_candidates.npz')==native['candidate_file_sha256']
assert sha(P/'nested_membership.npz')==prep['membership_sha256']
oldpath=R/'t2i/gpu_t2i_train_p256_r1024.npz';basepath=R/'t2i/base_pca_control/base_local_pca.npy'
assert sha(oldpath)==prep['original_candidate_sha256']
assert sha(basepath)=='f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23'
inputs={str(p):sha(p) for p in [P/'preparation_manifest.json',P/'native_complete.json',P/'native_manifest.json',P/'parity.json',P/'nested_membership.npz',oldpath,basepath,P/'new_learn95232_candidates.npz']}
m=np.load(P/'nested_membership.npz');old=np.load(oldpath);new=np.load(P/'new_learn95232_candidates.npz')
fit=m['eligible_fit_rows'];shuffled=m['shuffled_fit_rows'];hold=m['holdout_rows']
assert np.array_equal(shuffled,np.random.default_rng(20261126).permutation(fit))
oldids=old['ids'];oldqid=old['query_ids'];newids=new['ids'];newqid=new['query_ids']
assert newids.shape==(95232,1024) and ah(newqid.astype('<i8'))==prep['new_source_ids_sha256']
assert np.array_equal(np.sort(fit),np.sort(shuffled)) and not np.intersect1d(fit,hold).size
assert newids.min()>=0 and newids.max()<10000000
D.mkdir();files={}
def raw(name,x):
 p=D/(name+'.u32' if x.dtype.itemsize==4 else name+'.u64');x.tofile(p)
 files[name]=dict(path=str(p),sha256=sha(p),shape=list(x.shape),dtype=x.dtype.str)
trainqid=np.concatenate([oldqid[shuffled],newqid]).astype('<u8');holdqid=oldqid[hold].astype('<u8')
assert len(np.unique(trainqid))==126976 and len(np.unique(holdqid))==1024 and not np.intersect1d(trainqid,holdqid).size
raw('train',np.concatenate([oldids[shuffled],newids]).astype('<u4'))
raw('holdout',oldids[hold].astype('<u4'));raw('base',np.load(basepath).astype('<u4'))
raw('train_query_ids',trainqid);raw('holdout_query_ids',holdqid)
large=D/'fit126976.npz';np.savez_compressed(large,ids=np.concatenate([oldids[fit],newids]),query_ids=np.concatenate([oldqid[fit],newqid]))
manifest=dict(sizes=[1024,8192,31744,126976],policy_fingerprint=sha(P/'native_manifest.json'),files=files,prefix_query_id_sha256={str(n):ah(trainqid[:n]) for n in [1024,8192,31744,126976]},prior31744_sorted_query_id_sha256=ah(np.sort(oldqid[fit]).astype('<u8')),source_sha256=sha(__file__),inputs=inputs,large_fit=dict(path=str(large),sha256=sha(large),order='original eligible31744 source rows then frozen new95232'),counter_order='seed20261126 shuffled eligible31744 then frozen new95232',scope='Same training sets; counter prefixes preserve nested membership; no heldout fitting, reserved candidate access or evaluation')
for p,h in inputs.items():assert sha(p)==h
assert sha(__file__)==selfhash
(D/'counter_input_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(dict(complete=True,manifest_sha256=sha(D/'counter_input_manifest.json'),large_fit=manifest['large_fit'])),flush=True)
