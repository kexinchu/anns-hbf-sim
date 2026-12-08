#!/usr/bin/env python3
"""Bounded native CPU capture: constructed operations on genuine SIFT vectors.
No HBF model, no physical-GC inference, no latency comparison.
"""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
from pathlib import Path
import json,time,hashlib,struct,resource,platform,sys
import numpy as np
import astervec
R=Path(__file__).resolve().parent
OUT=R/'native_capture_20k'
OUT.mkdir(exist_ok=False)
DBPATH=OUT/'db'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def fbin(name):
 p=R/name
 with p.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(p,dtype='<f4',offset=8,shape=(n,d),mode='r')
x=fbin('sift_first150k.fbin');queries=fbin('sift_query_first256.fbin')
trace=(OUT/'events.jsonl').open('x',buffering=1)
seq=0;version=0;active={i:i for i in range(20000)};failures=[];quality=[]
def emit(event,**kw):
 global seq
 trace.write(json.dumps({'seq':seq,'monotonic_ns':time.monotonic_ns(),'event':event,'dataset_version':version,**kw})+'\n');seq+=1

def snapshot(label):
 files=[]
 for p in sorted(DBPATH.rglob('*')):
  if p.is_file():files.append({'path':str(p.relative_to(DBPATH)),'bytes':p.stat().st_size})
 io={}
 for line in Path('/proc/self/io').read_text().splitlines():
  k,v=line.split(':');io[k]=int(v)
 emit('snapshot',label=label,files=files,proc_io=io,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,delete_stats=db.delete_stats())

def search_phase(label):
 ids=np.array(sorted(active),np.int64);rows=np.array([active[int(i)] for i in ids],np.int64)
 base=np.asarray(x[rows]);norms=np.einsum('ij,ij->i',base,base)
 active_hash=hashlib.sha256(np.column_stack([ids,rows]).astype('<i8').tobytes()).hexdigest()
 for qi in range(32):
  q=np.asarray(queries[qi]);dist=norms+np.dot(q,q)-2*(base@q)
  exact=ids[np.lexsort((ids,dist))[:10]].tolist()
  emit('query_begin',phase=label,query_row=qi,active_count=len(active),active_id_row_sha256=active_hash)
  hits=db.search(q,k=10,ef_search=128)
  returned=[int(h['id']) for h in hits]
  bad=[i for i in returned if i not in active]
  if bad:failures.append({'phase':label,'query_row':qi,'inactive_ids':bad})
  recall=len(set(returned)&set(exact))/10
  quality.append({'phase':label,'query_row':qi,'recall10':recall})
  emit('query_end',phase=label,query_row=qi,returned_ids=returned,returned_distances=[float(h['distance']) for h in hits],exact_current_ids=exact,recall10=recall,inactive_ids=bad)

def mutate(op,logical_id,row=None):
 global version
 args={'logical_id':logical_id,'input_train_row':row,'prior_train_row':active.get(logical_id)}
 if row is not None:args['input_vector_sha256']=hashlib.sha256(np.asarray(x[row]).tobytes()).hexdigest()
 emit(op+'_begin',**args)
 if op=='insert':db.insert(logical_id,np.asarray(x[row]));active[logical_id]=row
 elif op=='update':db.update(logical_id,np.asarray(x[row]));active[logical_id]=row
 else:db.delete(logical_id);del active[logical_id]
 version+=1
 emit(op+'_ack',**args)

opts=astervec.AsterVecDBOptions();opts.dim=128;opts.vector_file_path=str(DBPATH/'vectors.bin');opts.reinit=True
opts.block_cache_bytes=8<<20;opts.paged_max_cached_pages=256;opts.edge_cache_size=10000;opts.vec_file_capacity=21000
opts.enable_stats=True;opts.log_file_path=str(OUT/'engine_stats.log')
settings={k:(str(getattr(opts,k)) if k=='metric' else getattr(opts,k)) for k in dir(opts) if not k.startswith('_')}
manifest={'scope':'genuine SIFT, constructed deterministic serial action schedule, actual native engine events; no production-arrival or HBF claim','engine':'aster-vec 0.2.2 official binary wheel; not pinned LSM-Vec paper benchmark','binary':str(astervec.__file__),'binary_sha256':sha(astervec.__file__),'python':sys.version,'platform':platform.platform(),'cpu_affinity':sorted(os.sched_getaffinity(0)),'settings':settings,'inputs':{name:sha(R/name) for name in ['sift_first150k.fbin','sift_query_first256.fbin']},'source_sha256':sha(__file__),'consistency':'serial acknowledged operations; wrapper dataset version is external audit state, not engine MVCC/atomic graph snapshot','quality':'exact top10 of active original FP32 vectors; native engine SQ8 may differ','schedule':'initial train[0:20000]; 2 epochs, each insert32, delete16, update16; 32 original test queries after build and each mutation phase','copy_scope':'API ops, file sizes and proc IO only; no record-copy identities or physical NAND map'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
emit('open_begin');db=astervec.AsterVecDB.open(str(DBPATH),opts);emit('open_end')
emit('build_begin',n=20000);report=db.bulk_build(np.asarray(x[:20000]),threads=2);emit('build_end',report=report)
search_phase('initial');snapshot('initial')
for e in range(2):
 for j in range(32):mutate('insert',20000+e*32+j,100000+e*32+j)
 search_phase(f'epoch{e}_insert');snapshot(f'epoch{e}_insert')
 for j in range(16):mutate('delete',64+e*16+j)
 search_phase(f'epoch{e}_delete');snapshot(f'epoch{e}_delete')
 for j in range(16):mutate('update',e*16+j,100064+e*16+j)
 search_phase(f'epoch{e}_update');snapshot(f'epoch{e}_update')
emit('flush_begin');db.flush_vector_writes();emit('flush_end');snapshot('flushed')
emit('close_begin');db.close();emit('close_end');trace.close()
summary={'completed':True,'events':seq,'inserts':64,'deletes':32,'updates':32,'queries':len(quality),'versions':version,'active_count':len(active),'inactive_return_failures':failures,'recall10_mean':float(np.mean([z['recall10'] for z in quality])),'recall10_by_phase':{label:float(np.mean([z['recall10'] for z in quality if z['phase']==label])) for label in sorted(set(z['phase'] for z in quality))},'events_sha256':sha(OUT/'events.jsonl'),'native_log_exists':(OUT/'engine_stats.log').exists(),'limitations':manifest['copy_scope']}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
assert not failures,failures
