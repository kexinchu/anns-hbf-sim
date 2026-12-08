"""CPU/NVMe-only export from immutable real GPU candidate traces; imports no CUDA."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ctypes as C,hashlib,json,pathlib,socket,time,threading,shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
assert socket.gethostname()=='kexin-server'
SOURCE=pathlib.Path('/home/kexin/native-anns-io-diagnosis-20261118')
TRACE=SOURCE/'demand_diagnostic_v1_quality'
OUT=pathlib.Path('/home/kexin/anns-distance-shapes-20261119/bigann-fixed-r20000')
DATA=pathlib.Path('/data/bigann1b-gate')
N,R,D=1024,20000,128
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def stat(p):
 s=p.stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)
OUT.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,OUT/'export_bigann.py')
rows=sorted(json.loads((TRACE/'results.json').read_text())['rows'],key=lambda x:x['rid'])
assert len(rows)==N and [x['rid'] for x in rows]==list(range(N))
rawpaths=[DATA/'imi-runs/cells.bin',pathlib.Path('/home/kexin/bigann1b-imi-runs/cells.bin')]
source_paths=[SOURCE/'native_io.so',SOURCE/'native_io.cpp',SOURCE/'raw_uring.hpp',TRACE/'results.json',DATA/'query.bin']
source_hashes={str(p):sha(p) for p in source_paths}
raw_before={str(p):stat(p) for p in rawpaths}
queries_source=np.memmap(DATA/'query.bin','u1','r',offset=8,shape=(10000,D))
original=np.memmap(DATA/'base.bin','u1','r',offset=8,shape=(1000000000,D))
vectors=np.lib.format.open_memmap(OUT/'vectors.npy',mode='w+',dtype='u1',shape=(N,R,D))
ids=np.lib.format.open_memmap(OUT/'ids.npy',mode='w+',dtype='<u4',shape=(N,R))
queries=np.lib.format.open_memmap(OUT/'queries.npy',mode='w+',dtype='u1',shape=(N,D))
qids=np.array([x['qid'] for x in rows],dtype='<i8');np.save(OUT/'qids.npy',qids)
queries[:]=queries_source[qids]
class Stats(C.Structure):
 _fields_=[(x,C.c_uint64) for x in ['pages','hits','extents','read_bytes','start_ns','done_ns','error','events_written','cache_entries','cache_capacity']]
lib=C.CDLL(str(SOURCE/'native_io.so'),use_errno=True)
lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int];lib.io_create_ex.restype=C.c_void_p
lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(Stats),C.c_void_p,C.c_size_t];lib.io_read.restype=C.c_int
lib.gather_records.argtypes=[C.c_void_p]*4+[C.c_size_t]
lib.io_destroy.argtypes=[C.c_void_p]
ctx=lib.io_create_ex(*(str(p).encode() for p in rawpaths),32,0,4,32)
assert ctx,('native context failed',C.get_errno())
tls=threading.local();started=time.time();completed=[]
manifest=dict(complete=False,shape=dict(vectors=[N,R,D],ids=[N,R],queries=[N,D]),dtype=dict(vectors='uint8',ids='uint32 little endian',queries='uint8'),source_hashes=source_hashes,raw_file_stat=raw_before,scope='Actual immutable candidate positions -> native O_DIRECT pages -> 132-byte records. uint32 ID from first four record bytes, not trace position. GPU not invoked. Export time is not an ANN performance measurement.',split=dict(tuning_rows=[0,128],confirmation_rows=[128,256],additional_confirmation_rows=[256,1024],note='Half-open intervals; original ANN quality queries were previously exposed. This split separates GPU-kernel tuning/confirmation only.'))
write(OUT/'manifest.json',manifest)
def export_one(row):
 rid=row['rid'];qid=row['qid']
 if not hasattr(tls,'pages'):
  tls.pages=np.empty((2*R,4096),'u1');tls.raw=np.empty((R,132),'u1');tls.pages[:,0]=0
 f=TRACE/f'request_{rid}_demands.npz'
 with np.load(f) as z:
  assert int(z['rid'])==rid and int(z['qid'])==qid
  keys=z['page_keys'];positions=z['positions'];indices=z['page_indices'];within=z['within']
 assert len(positions)==R and hashlib.sha256(positions.tobytes()).hexdigest()==row['candidate_position_sha256']
 assert hashlib.sha256(keys.tobytes()).hexdigest()==row['page_key_sha256']
 st=Stats();rc=lib.io_read(ctx,keys.ctypes.data,len(keys),tls.pages.ctypes.data,8,64,C.byref(st),None,0)
 assert rc==0 and st.error==0,(rid,rc,st.error)
 assert st.pages==row['page_count'] and st.read_bytes==row['io_stats']['read_bytes'] and st.extents==row['io_stats']['extents']
 lib.gather_records(tls.pages.ctypes.data,indices.ctypes.data,within.ctypes.data,tls.raw.ctypes.data,R)
 actual_ids=tls.raw[:,:4].copy().reshape(-1).view('<u4')
 assert int(actual_ids.max())<1000000000 and len(np.unique(actual_ids))==R
 # Validate full candidate-set exact top10 against the same real run, not only a sample.
 delta=tls.raw[:,4:].astype('i4')-queries[rid].astype('i4')
 distances=np.sum(delta*delta,axis=1,dtype='u8')
 packed=(distances<<np.uint64(32))|actual_ids.astype('u8')
 top=np.sort(np.partition(packed,9)[:10])
 assert (top&np.uint64(0xffffffff)).tolist()==row['output_ids']
 assert (top>>np.uint64(32)).tolist()==row['output_distances']
 pick=np.linspace(0,R-1,16,dtype='i8')
 assert np.array_equal(original[actual_ids[pick]],tls.raw[pick,4:])
 ids[rid]=actual_ids;vectors[rid]=tls.raw[:,4:]
 return dict(rid=rid,qid=qid,trace_sha256=sha(f),ids_sha256=hashlib.sha256(actual_ids.tobytes()).hexdigest(),vectors_sha256=hashlib.sha256(tls.raw[:,4:].copy().tobytes()).hexdigest(),page_count=int(st.pages),extents=int(st.extents),read_bytes=int(st.read_bytes),cpu_exact_top10_equal=True,original_record_spotchecks=16)
try:
 with ThreadPoolExecutor(max_workers=4) as pool:
  for item in pool.map(export_one,rows):
   completed.append(item)
   if len(completed)%32==0:
    print(json.dumps(dict(completed=len(completed),elapsed_s=time.time()-started)),flush=True)
    write(OUT/'progress.json',dict(complete=False,completed=len(completed)))
finally:
 lib.io_destroy(ctx)
vectors.flush();ids.flush();queries.flush()
assert raw_before=={str(p):stat(p) for p in rawpaths}
assert source_hashes=={str(p):sha(p) for p in source_paths}
write(OUT/'query_validation.json',completed)
manifest.update(complete=True,elapsed_export_s=time.time()-started,validated_queries=N,original_record_spotchecks=N*16,outputs={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in [OUT/'vectors.npy',OUT/'ids.npy',OUT/'queries.npy',OUT/'qids.npy']})
write(OUT/'manifest.json',manifest);write(OUT/'progress.json',dict(complete=True,completed=N))
print(json.dumps(dict(complete=True,output=str(OUT),elapsed_s=time.time()-started)),flush=True)
