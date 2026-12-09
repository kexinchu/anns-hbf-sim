"""CPU-only real SSD replay; run only on kexin-server."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ctypes as C
import concurrent.futures as F
import hashlib,json,time,socket,resource
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'source'
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
TRACE=Path('/home/kexin/native-anns-timeline-20261118/trace8_v1_trace1_pass0')
P=4096; FILE=1<<38
SF='pages hits extents read_bytes start_ns done_ns error events_written cache_entries cache_capacity'.split()
EF='enqueue_ns start_ns read_begin_ns read_end_ns copy_end_ns disk first_page length_pages requested_pages worker'.split()
class Stats(C.Structure): _fields_=[(x,C.c_uint64) for x in SF]
class Event(C.Structure): _fields_=[(x,C.c_uint64) for x in EF]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
lib=C.CDLL(str(SRC/'native_io.so'))
lib.io_create_ex.argtypes=[C.c_char_p,C.c_char_p,C.c_int,C.c_uint64,C.c_int,C.c_int];lib.io_create_ex.restype=C.c_void_p
lib.io_destroy.argtypes=[C.c_void_p]
lib.io_read.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_int,C.c_int,C.POINTER(Stats),C.POINTER(Event),C.c_size_t];lib.io_read.restype=C.c_int
lib.gather_records.argtypes=[C.c_void_p]*4+[C.c_size_t]
demands=[dict(np.load(TRACE/f'request_{i}_demands.npz')) for i in range(8)]
queries=np.memmap('/data/bigann1b-gate/query.bin','u1','r',offset=8,shape=(10000,128))
slots=[]
for _ in range(4):
 pages=np.empty((40000,P),'u1');pages.fill(0)
 slots.append((pages,np.empty((20000,132),'u1'),(Event*40000)()))
manifest=dict(host=socket.gethostname(),scope='fixed-candidate CPU/SSD diagnostic; excludes candidate generation',
 input_sha={str(TRACE/f'request_{i}_demands.npz'):sha(TRACE/f'request_{i}_demands.npz') for i in range(8)},
 source_sha={str(p):sha(p) for p in [Path(__file__),SRC/'native_io.so',SRC/'native_io.cpp',SRC/'raw_uring.hpp']},
 active=4,depth=32,backend=2,cache_bytes=0,extent_pages=64,order=[0,8,8,0],
 allocated_page_bytes=4*40000*P,allocated_raw_bytes=4*20000*132,allocated_event_bytes=4*40000*C.sizeof(Event),
 backend_buffer_bytes=32*256*P,wall_anchor_ns=time.time_ns(),monotonic_anchor_ns=time.monotonic_ns())
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
allruns=[];refs={}
for run,gap in enumerate([0,8,8,0]):
 ctx=lib.io_create_ex(b'/data/bigann1b-gate/imi-runs/cells.bin',b'/home/kexin/bigann1b-imi-runs/cells.bin',32,0,2,32)
 assert ctx
 folder=OUT/f'run{run}_gap{gap}';folder.mkdir()
 (folder/'diskstats_before.txt').write_text(Path('/proc/diskstats').read_text())
 def worker(slotno):
  rows=[];pages,raw,events=slots[slotno]
  for i in range(slotno,8,4):
   d=demands[i];keys=d['page_keys'];inds=d['page_indices'];within=d['within'];qid=int(d['qid'])
   begin=time.monotonic_ns();st=Stats()
   rc=lib.io_read(ctx,keys.ctypes.data,len(keys),pages.ctypes.data,gap,64,C.byref(st),events,len(events))
   assert rc==0 and st.error==0 and st.events_written==st.extents
   lib.gather_records(pages.ctypes.data,inds.ctypes.data,within.ctypes.data,raw.ctypes.data,len(inds))
   ids=raw[:,:4].copy().reshape(-1).view('<u4');vec=raw[:,4:].astype('i4')
   dist=np.sum((vec-queries[qid].astype('i4'))**2,axis=1,dtype='u8')
   score=(dist<<np.uint64(32))|ids.astype('u8');winners=np.argsort(score)[:10]
   finish=time.monotonic_ns()
   ev=np.array([[getattr(e,n) for n in EF] for e in events[:st.events_written]],dtype='u8')
   assert np.all(ev[:,0]<=ev[:,1]) and np.all(ev[:,1]<=ev[:,2]) and np.all(ev[:,2]<=ev[:,3]) and np.all(ev[:,3]<=ev[:,4])
   ready=np.zeros(len(keys),'u8');coverage=np.zeros(len(keys),'u4')
   for e in ev:
    lo=int(e[5])*FILE+int(e[6]);hi=lo+int(e[7])
    a,b=np.searchsorted(keys,[lo,hi]);ready[a:b]=e[4];coverage[a:b]+=1
    assert b-a==e[8]
   assert np.all(coverage==1) and np.all(ready>=st.start_ns)
   recordready=ready[inds].copy();cross=within+132>P
   assert np.all(keys[inds[cross]+1]==keys[inds[cross]]+1)
   recordready[cross]=np.maximum(recordready[cross],ready[inds[cross]+1])
   output=dict(ids=ids[winners].tolist(),distances=dist[winners].tolist(),raw_sha=digest(raw),pages_sha=digest(pages[:len(keys)]))
   first=refs.setdefault(i,output);assert first==output
   full=(int(ready.max())-st.start_ns)/1e6;winner=(int(recordready[winners].max())-st.start_ns)/1e6
   np.savez_compressed(folder/f'q{i}_trace.npz',events=ev,page_keys=keys,page_ready_ns=ready,record_ready_ns=recordready,ids=ids,distances=dist,winner_indices=winners)
   row=dict(qid=qid,request=i,gap=gap,begin_ns=begin,finish_ns=finish,io_ms=(st.done_ns-st.start_ns)/1e6,
    cpu_rerank_tail_ms=(finish-st.done_ns)/1e6,pages=len(keys),extents=int(st.extents),read_bytes=int(st.read_bytes),
    first_record_ms=(int(recordready.min())-st.start_ns)/1e6,half_records_ms=float(np.quantile(recordready.astype('i8')-int(st.start_ns),.5))/1e6,
    all_pages_ms=full,true_top10_ready_ms=winner,oracle_remaining_ms=full-winner,
    fraction_records_ready_at_true_top10=float(np.mean(recordready<=recordready[winners].max())),output=output)
   rows.append(row)
  return rows
 begin=time.monotonic_ns();cpu=time.process_time_ns()
 try:
  with F.ThreadPoolExecutor(max_workers=4) as pool: rows=sum(list(pool.map(worker,range(4))),[])
 finally: lib.io_destroy(ctx)
 end=time.monotonic_ns()
 result=dict(run=run,gap=gap,elapsed_ms=(end-begin)/1e6,process_cpu_ms=(time.process_time_ns()-cpu)/1e6,
  timing_scope='includes detailed diagnostic mapping and trace serialization between requests; not serving QPS',rows=sorted(rows,key=lambda x:x['request']))
 (folder/'diskstats_after.txt').write_text(Path('/proc/diskstats').read_text())
 (folder/'summary.json').write_text(json.dumps(result,indent=2));allruns.append(result)
 print(json.dumps(dict(run=run,gap=gap,mean_io_ms=float(np.mean([r['io_ms'] for r in rows])),mean_oracle_ms=float(np.mean([r['oracle_remaining_ms'] for r in rows])))),flush=True)
summary=dict(complete=True,runs=allruns,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 caveat='All ready-time advantages involving true winners use hindsight, not a safe stopping rule. Small exposed cohort; fixed candidates; no measured full ANNS throughput.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
