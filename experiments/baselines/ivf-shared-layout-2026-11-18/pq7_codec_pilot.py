"""SOURCE ONLY query-free PQ8x7 training/codec correctness pilot; remote CPU only.
No corpus build, query/GT reads, GPU, quality claim or producer mutation.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,resource,signal,socket,time
from pathlib import Path
import numpy as np
import faiss
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';OUT=R/'resident7/codec_pilot_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def pack(labels):
 labels=np.asarray(labels);assert labels.ndim==2 and labels.shape[1]==8 and labels.dtype.kind in 'ui' and np.all(labels<128)
 out=np.zeros((len(labels),7),'u1')
 for s in range(8):
  v=labels[:,s].astype('u2');bit=s*7;byte,shift=divmod(bit,8);out[:,byte]|=((v<<shift)&255).astype('u1')
  if shift+7>8:out[:,byte+1]|=(v>>(8-shift)).astype('u1')
 return out

def unpack(code):
 code=np.asarray(code);assert code.dtype==np.uint8 and code.ndim==2 and code.shape[1]==7
 out=np.empty((len(code),8),'u1')
 for s in range(8):
  byte,shift=divmod(s*7,8);v=code[:,byte].astype('u2')>>shift
  if shift+7>8:v|=code[:,byte+1].astype('u2')<<(8-shift)
  out[:,s]=(v&127).astype('u1')
 return out

def bit_reference(code):
 bits=np.unpackbits(code,axis=1,bitorder='little').reshape(-1,8,7)
 return (bits.astype('u2')*(1<<np.arange(7))).sum(2).astype('u1')
def adc(code,book,probe):
 table=np.zeros((8,128),'f4');q=probe.reshape(8,16)
 for d in range(16):delta=book[:,:,d]-q[:,d,None];table+=delta*delta
 labels=unpack(code);score=np.zeros(len(code),'f4')
 for s in range(8):score+=table[s,labels[:,s]]
 return score

def direct_sequential(decoded,probe):
 score=np.zeros(len(decoded),'f4')
 for s in range(8):
  partial=np.zeros(len(decoded),'f4')
  for d in range(16):delta=decoded[:,s*16+d]-probe[s*16+d];partial+=delta*delta
  score+=partial
 return score
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=load(fp)
assert F['authorized_codec_pilot'] is True and F['threads']==1 and F['wall_seconds']==1800 and F['memory_bytes']==4*1024**3 and F['output_bytes']==128*1024**2
resource.setrlimit(resource.RLIMIT_AS,(F['memory_bytes'],F['memory_bytes']));resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.alarm(1800);faiss.omp_set_num_threads(1)
selfhash=sha(__file__);assert selfhash==F['source_sha256'];fh=sha(fp);assert faiss.__version__==F['faiss_version']
paths=dict(sample=O/'hierarchical/train_parents.npz',ids=O/'training_ids.npy',hier_manifest=O/'hierarchical/training_manifest.json',pq8_manifest=O/'pq8bit/training_manifest.json')
assert set(F['input_sha256'])==set(map(str,paths.values()))
for p,h in F['input_sha256'].items():assert sha(p)==h
z=np.load(paths['sample']);x=np.ascontiguousarray(z['residual']);ids=np.load(paths['ids']);assert x.dtype==np.float32 and x.shape==(65536,128) and np.isfinite(x).all() and np.array_equal(z['ids'],ids) and len(np.unique(ids))==65536
hm=load(paths['hier_manifest']);em=load(paths['pq8_manifest']);assert hm['query_training'] is False and em['query_training'] is False
assert ah(ids)==hm['sample_ids_sha256']==em['sample_ids_sha256']=='b60be83cd620c39dce95625878fa2adfbbf21e1fb0b8b406f125d77b99931a98'
assert ah(x)==em['sample_residual_sha256'];assert hm['samples']==em['samples']==65536
assert not OUT.exists();OUT.mkdir(parents=True);start=time.monotonic()
# Retain every Faiss owner; never take centroids from a temporary SWIG parent.
pq=faiss.ProductQuantizer(128,8,7);pq.cp.seed=20261118;pq.cp.niter=20
training_parameters=dict(seed=int(pq.cp.seed),niter=int(pq.cp.niter),nredo=int(pq.cp.nredo),max_points_per_centroid=int(pq.cp.max_points_per_centroid),min_points_per_centroid=int(pq.cp.min_points_per_centroid),provided_vectors=len(x),clusters_per_subquantizer=128,effective_training_vector_cap=min(len(x),128*int(pq.cp.max_points_per_centroid)),scope='Same provided65536 residual sample as prior controls, not necessarily same effective training population: Faiss may internally subsample according to clusters times max_points_per_centroid.')
pq.train(x);assert pq.code_size==7 and pq.M==8 and pq.nbits==7
book=faiss.vector_to_array(pq.centroids).reshape(8,128,16).copy();assert np.isfinite(book).all();faiss.write_ProductQuantizer(pq,str(OUT/'pq8x7.faiss'));np.save(OUT/'centroids_canonical.npy',book)
pqcheck=faiss.read_ProductQuantizer(str(OUT/'pq8x7.faiss'));pqcheck2=faiss.read_ProductQuantizer(str(OUT/'pq8x7.faiss'))
for owner in (pqcheck,pqcheck2):assert np.array_equal(faiss.vector_to_array(owner.centroids).reshape(8,128,16).copy(),book)
canonical=np.load(OUT/'centroids_canonical.npy');assert np.array_equal(canonical,book)
code=pq.compute_codes(x);assert code.dtype==np.uint8 and code.shape==(65536,7) and code.nbytes==65536*7
labels=unpack(code);assert np.array_equal(labels,bit_reference(code)) and np.array_equal(pack(labels),code)
decoded=pq.decode(code);manual=np.concatenate([book[s,labels[:,s]] for s in range(8)],axis=1);assert np.array_equal(decoded,manual)
# Every possible7bit label in every subquantizer, plus bit-boundary patterns.
patterns=np.vstack([np.zeros((1,8),'u1'),np.full((1,8),127,'u1'),np.tile(np.arange(128,dtype='u1')[:,None],(1,8)),np.arange(1024,dtype='u2').reshape(128,8)%128]).astype('u1')
packed=pack(patterns);assert np.array_equal(unpack(packed),patterns) and np.array_equal(bit_reference(packed),patterns)
assert np.array_equal(pq.decode(packed),np.concatenate([book[s,patterns[:,s]] for s in range(8)],axis=1))
# Independent Faiss flat assignment check on a predeclared256 training vectors.
# Any disagreement stops; do not relax near-tie semantics after observing results.
checks=[]
for s in range(8):
 flat=faiss.IndexFlatL2(16);flat.add(np.ascontiguousarray(book[s]));_,nearest=flat.search(np.ascontiguousarray(x[:256,s*16:(s+1)*16]),1)
 checks.append(bool(np.array_equal(nearest[:,0],labels[:256,s])))
assert all(checks),'Independent flat encoder differs: preserve failure, no tolerance fallback'
probes=np.vstack([np.zeros((1,128),'f4'),x[:8]]);scorehash=[]
for probe in probes:
 a=adc(code,book,probe);b=direct_sequential(decoded,probe);assert np.array_equal(a.view('u4'),b.view('u4')) and np.isfinite(a).all();scorehash.append(ah(a))
np.save(OUT/'sample_codes.u8.npy',code)
for p,h in F['input_sha256'].items():assert sha(p)==h
assert sha(fp)==fh and sha(__file__)==selfhash
assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=F['output_bytes']
result=dict(complete=True,freeze_sha256=fh,source_sha256=selfhash,input_sha256=F['input_sha256'],faiss_version=faiss.__version__,seed=20261118,niter=20,threads=1,samples=65536,code_bytes_per_vector=7,canonical_shape=[8,128,16],canonical_content_sha256=ah(book),pq_file_sha256=sha(OUT/'pq8x7.faiss'),canonical_file_sha256=sha(OUT/'centroids_canonical.npy'),sample_codes_file_sha256=sha(OUT/'sample_codes.u8.npy'),sample_ids_content_sha256=ah(ids),sample_residual_content_sha256=ah(x),checks=dict(faiss_owned_reload_twice=True,pack_unpack_independent_bits=True,all128labels_boundary_patterns=True,faiss_decode_centroids_exact=True,independent_flat_assignment_256=True,sequential_float32_adc_9_training_probes=True),adc_probe_sha256=scorehash,expected_full1b_code_bytes=7000000000,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Query-free training/codec CPU pilot only. ADC arithmetic parity is internal CPU reference, not measured GPU/native parity. No corpus build, actual query quality, residency, routing change or novel method.')
result['training_parameters']=training_parameters
t=OUT/'complete.tmp'
with t.open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
t.replace(OUT/'complete.json');print('COMPLETE',flush=True)
