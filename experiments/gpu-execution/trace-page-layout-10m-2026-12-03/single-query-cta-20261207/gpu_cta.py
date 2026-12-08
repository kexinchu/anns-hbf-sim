import os,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;OLD=Path('/dev/shm/single-query-opt-kec-20261206');V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');ROOT=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
os.environ.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUPY_CACHE_DIR=str(P/'cupy'),CUDA_CACHE_PATH=str(P/'cuda'))
import numpy as np
from trace_io import read_trace

def guard():
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 assert all('GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80' not in l or int(l.split(',')[1])==os.getpid() for l in text.splitlines()),text

def main():
 guard();import cupy as cp
 cp.get_default_memory_pool().set_limit(size=2<<30);mod=cp.RawModule(path=str(P/'queue.cubin'));old=cp.RawModule(path=str(OLD/'score.cubin'))
 rng=np.random.default_rng(202612069);records=rng.normal(size=(4096,264)).astype('f4');query=rng.normal(size=200).astype('f4');x=cp.asarray(records);q=cp.asarray(query);ids=rng.choice(10000000,4096,False).astype('u4');rows=cp.zeros(10000000,'u4');rows[cp.asarray(ids)]=cp.arange(4096,dtype='u4');out=cp.empty(10000000,'f4');credit=cp.zeros(1,'u4');err=cp.zeros(1,'u4');desc=cp.zeros((32,8),'u4');stream=cp.cuda.Stream(non_blocking=True)
 def fixture(p,n,state=2):
  a=np.zeros((32,8),'u4');counts=np.ones(p,dtype=int);left=n-p
  # deterministic mixed1/2/3 vector pages, tail included
  for i in range(left):counts[i%p]+=1
  pos=0
  for i,c in enumerate(counts):a[i,0]=state;a[i,1]=c;a[i,2:2+c]=ids[pos:pos+c];pos+=c
  desc.set(a);mod.get_function('reset_queue')((1,),(32,),());return a
 def call(p,split,fresh,fused,check=0):
  if fused:mod.get_function('fused')((p,),(128,),(x,q,desc,rows,out,credit,err,np.int32(split),np.int32(fresh),np.int32(check)))
  else:
   if fresh:mod.get_function('acquire')((1,),(32,),(desc,np.int32(p),err,np.int32(fresh),np.int32(check)))
   mod.get_function('score_only')((p,),(128,),(x,q,desc,rows,out))
   if fresh:mod.get_function('release')((1,),(32,),(desc,np.int32(p),credit,np.int32(split),np.int32(fresh)))
 def measure(fn):
  cp.cuda.get_current_stream().synchronize()
  with stream:
   fn();stream.synchronize();stream.begin_capture()
   for j in range(16):fn()
   graph=stream.end_capture();graph.launch(stream);stream.synchronize();samples=[]
   for _ in range(5):
    a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)*1000/16)
  return dict(us=float(np.median(samples)),samples_us=samples)
 checks=[]
 for p,n in [(1,1),(1,3),(2,3),(7,13),(16,47),(32,96)]:
  refids=cp.asarray(ids[:n]);old.get_function('score_warp')(((n+3)//4,),(128,),(x,q,refids,rows,out,np.int32(n)));expected=cp.asnumpy(out[refids]).view('u4')
  for split in [0,1]:
   for fresh in [0,1]:
    for fused in [0,1]:
     fixture(p,n,0 if fresh else 2);err.fill(0);credit.fill(32)
     if fresh:
      mod.get_function('reserve_once')((1,),(32,),(desc,np.int32(p),credit,err));mod.get_function('publish_once')((1,),(32,),(desc,np.int32(p),credit,err,np.int32(split)))
     if fresh:mod.get_function('dispatch_once')((1,),(32,),(np.int32(p),err))
     call(p,split,fresh,fused,1);assert not int(err.get()[0]);assert int(credit.get()[0])==32;assert np.array_equal(cp.asnumpy(out[refids]).view('u4'),expected)
     if fresh:assert np.all(desc.get()[:p,0]==0)
     checks.append([p,n,split,fresh,fused])
 fixture(2,6,0);err.fill(0);call(2,1,1,1,1);assert int(err.get()[0])==2
 desc.fill(0);err.fill(0);mod.get_function('concurrent_gate')((2,),(32,),(desc,err,np.int32(10000)));assert int(err.get()[0])==0
 desc.fill(0);err.fill(0);mod.get_function('reset_queue')((1,),(32,),());mod.get_function('fifo_gate')((2,),(32,),(desc,err,np.int32(10000)));assert int(err.get()[0])==0
 desc.fill(0);err.fill(0);mod.get_function('reuse_gate')((2,),(128,),(desc,err,np.int32(10000)));assert int(err.get()[0])==0
 (P/'GPU_GATE.json').write_text(json.dumps(dict(pass_=True,cases=len(checks),wrong_state_rejected=True,concurrent_generations=10000,fifo_generations=10000,cta_reuse_generations=10000,checks=checks)))
 # Real input equivalence: unchanged graph-search paths follow from bitwise score identity to previous warp.
 meta=json.loads((ROOT/'inputs.json').read_text());X=np.memmap(meta['base'],'f4',mode='r',shape=(25000000,200));qs=np.load(ROOT/'followup/queries.npy');frozen=json.loads((V/'data/frozen.json').read_text());real=[]
 for m in ['A','Ac','B','C']:
  for qi in range(2):
   guard();t=read_trace(V/'data/test'/f'{m}_w16'/f'{qi:04}.bin');logical=np.array(sorted({int(v) for w in t['waves'] for v in w['ids']}),'u4');rec=np.zeros((len(logical),264),'f4');rec[:,:200]=X[logical];x=cp.asarray(rec);q=cp.asarray(qs[4096+frozen['test_qids'][qi]]);rows[cp.asarray(logical)]=cp.arange(len(logical),dtype='u4');ref=cp.asarray(logical)
   old.get_function('score_warp')(((len(logical)+3)//4,),(128,),(x,q,ref,rows,out,np.int32(len(logical))));expected=cp.asnumpy(out[ref]).view('u4').copy()
   for split in [0,1]:
    for start in range(0,len(logical),96):
     chunk=logical[start:start+96];p=(len(chunk)+2)//3;a=np.zeros((32,8),'u4')
     for j in range(p):v=chunk[j*3:j*3+3];a[j,0]=2;a[j,1]=len(v);a[j,2:2+len(v)]=v
     desc.set(a);mod.get_function('reset_queue')((1,),(32,),());call(p,split,1,1,1)
    assert np.array_equal(cp.asnumpy(out[ref]).view('u4'),expected)
   real.append(dict(method=m,query=qi,scores=len(logical),answers=t['answers'].tolist()));print('REAL GATE',m,qi,flush=True)
 (P/'REAL_GATE.json').write_text(json.dumps(dict(pass_=True,cases=real)))
 x=cp.asarray(records);q=cp.asarray(query);rows[cp.asarray(ids)]=cp.arange(4096,dtype='u4');fits=[];producer=[]
 for split in [0,1]:
  for p in range(1,33):
   guard();fixture(p,p,0);credit.fill(32);err.fill(0);tm=cp.empty((2049,3),'u8');mod.get_function('producer_probe')((1,),(32,),(desc,np.int32(p),credit,err,tm,np.int32(split),np.int32(2048)));raw=tm.get();ratio=float(raw[-1,0])/float(raw[-1,1]);times=raw[32:-1]*ratio;np.save(P/f'producer_raw_s{split}_p{p}.npy',raw);assert int(err.get()[0])==0 and int(credit.get()[0])==32
   producer.append(dict(split=split,pages=p,ns_per_cycle=ratio,reserve_ns=float(np.median(times[:,0])),publish_ns=float(np.median(times[:,1])),dispatch_ns=float(np.median(times[:,2])),reserve_p95_ns=float(np.percentile(times[:,0],95)),publish_p95_ns=float(np.percentile(times[:,1],95))))
   for n in range(p,3*p+1):
    fixture(p,n)
    for fresh in [0,1]:
     for fused in [0,1]:fits.append(dict(split=split,pages=p,n=n,fresh=fresh,fused=fused,**measure(lambda:call(p,split,fresh,fused))))
   print('FIT',split,p,flush=True)

 observer=cp.cuda.Stream(non_blocking=True);worker=cp.cuda.Stream(non_blocking=True);profiles=[]
 stamp=cp.zeros(32,'u8');meta_ob=cp.zeros(3,'u8');tm_ob=cp.zeros(2050,'u8');mask=cp.zeros(1,'u4')
 for split in [0,1]:
  for p in range(1,33):
   guard();samples=[]
   for rep in range(64):
    fixture(p,3*p);credit.fill(32-p if not split else 32);err.fill(0);stamp.fill(0);cp.cuda.get_current_stream().synchronize()
    with observer:mod.get_function('observe_probe')((1,),(32,),(desc,np.int32(p),stamp,meta_ob,err))
    with worker:call(p,split,1,1,1)
    worker.synchronize();observer.synchronize();assert int(err.get()[0])==0 and int(credit.get()[0])==32
    v=stamp.get()[:p].astype('f8');mt=meta_ob.get();ratio=float(mt[0])/float(mt[1]);samples.append(dict(cycles=v.tolist(),ns_per_cycle=ratio,lead_ns=((v.max()-v)*ratio).tolist(),poll_iterations=int(mt[2])))
   leads=np.array([v['lead_ns'] for v in samples]);profiles.append(dict(split=split,pages=p,mean_lead_ns=leads.mean(axis=0).tolist(),p05_lead_ns=np.percentile(leads,5,axis=0).tolist(),p95_lead_ns=np.percentile(leads,95,axis=0).tolist(),samples=samples));print('RETIRE',split,p,flush=True)
 fixture(32,96);mod.get_function('observe_cost')((1,),(32,),(desc,tm_ob,mask,np.int32(2048)));rt=tm_ob.get();ratio=float(rt[-2])/float(rt[-1]);scan_ns=float(np.median(rt[32:-2]*ratio))
 (P/'retirement.json').write_text(json.dumps(dict(profiles=profiles,scan_ns=scan_ns,scan_cycles=rt.tolist(),scan_ns_per_cycle=ratio,scope='one observer warp clock; lead relative to last observed CTA, common kernel tail uncalibrated; uniform3vector pages'),indent=2))
 (P/'calibration.json').write_text(json.dumps(dict(scores=fits,producer=producer,scope='warm instruction microcalibration; persistent producer timing excludes launch; consumer cost includes kernel launches; no physical DMA'),indent=2))
 # Per-shape faster accepted fused/unfused sequence is offered equally to all algorithms.
 common=[l for l in (OLD/'cost_warp.txt').read_text().splitlines() if l.startswith(('M ','C '))]
 dispatch=[]
 for split in [0,1]:
  cost=list(common)+[f'O 1 {int(np.ceil(scan_ns*1000))}']
  for p in range(1,33):
   r=next(r for r in producer if r['split']==split and r['pages']==p);cost += [f"R {p} {int(np.ceil(r['reserve_ns']*1000))}",f"P {p} {int(np.ceil(r['publish_ns']*1000))}",f"D {p} {int(np.ceil(r['dispatch_ns']*1000))}"]
   for n in range(p,3*p+1):
    for fresh in [0,1]:
     r=min((r for r in fits if (r['split'],r['pages'],r['n'],r['fresh'])==(split,p,n,fresh) and (not fresh or r['fused']==1)),key=lambda r:r['us']);cost.append(f"S {fresh*100000+p*128+n} {int(np.ceil(r['us']*1e6))}");dispatch.append(r)
  (P/f'cost_s{split}.txt').write_text('\n'.join(cost)+'\n')
 for split in [0,1]:
  rows=[]
  for r in profiles:
   if r['split']==split:
    for i,ns in enumerate(r['mean_lead_ns']):rows.append(f"{r['pages']} {i} {int(round(ns*1000))}")
  (P/f'lead_s{split}.txt').write_text('\n'.join(rows)+'\n')
 (P/'dispatch.json').write_text(json.dumps(dispatch,indent=2));guard();(P/'GPU_COMPLETE.json').write_text(json.dumps(dict(pass_=True,real_cases=len(real),cost_shapes=len(fits),producer_shapes=len(producer))))
if __name__=='__main__':main()
