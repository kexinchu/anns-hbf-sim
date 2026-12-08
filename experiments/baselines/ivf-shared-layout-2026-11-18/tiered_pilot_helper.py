import numpy as np,cupy as cp,json,time
from radix_select import select
from pathlib import Path
O=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');gt=np.memmap('/data/bigann1b-gate/gt.bin','<u4','r',offset=8,shape=(10000,100))
def bench(fn,flush):
 warm=fn();cp.cuda.Stream.null.synchronize();stream=cp.cuda.Stream(non_blocking=True)
 with stream:stream.begin_capture();out=fn();graph=stream.end_capture()
 graph.launch(stream);stream.synchronize();times=[]
 for rep in range(7):
  flush+=1;cp.cuda.Stream.null.synchronize();a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();times.append(float(cp.cuda.get_elapsed_time(a,b)))
 return cp.asnumpy(out[0]),cp.asnumpy(out[1]),dict(cuda_ms=times,median_ms=float(np.median(times)))
def process(qi,z,codes,raws,addresses,cells,route_centers,models,counts,starts,adc,flush):
 raw=np.concatenate(raws);addr=np.concatenate(addresses);n=len(raw);route=cp.asarray(np.repeat(np.arange(len(cells),dtype='i4'),counts[cells]));cent=cp.asarray(route_centers);q=cp.asarray(z);books={};packed={}
 for key,(pq,_) in models.items():
  import faiss
  books[key]=cp.asarray(faiss.vector_to_array(pq.centroids).reshape(8,pq.ksub,16));packed[key]=np.concatenate(codes[key])
 codeaddr=np.concatenate([np.uint64(int(c)%2)*np.uint64(1<<50)+(np.uint64(starts[int(c)%2][int(c)//2])+np.arange(int(counts[c]),dtype='uint64'))*6 for c in cells]);trace={};rows=[]
 def runner(block,key,k,positions=None):
  pq=models[key][0];sub=books[key]
  def fn():
   local=block.copy();rq=(q-cent).reshape(-1,8,1,16);table=((sub[None]-rq)**2).sum(3);rr=route if positions is None else route[positions];d=cp.empty(len(local),'f4');adc(((len(local)+255)//256,),(256,),(local,rr,table,d,np.int32(len(local)),np.int32(pq.nbits),np.int32(pq.code_size),np.int32(pq.ksub)));return select(d,k),d
  return fn
 def quality(pos):
  r=raw[pos];exact=((r['v'].astype('i4')-z.astype('i4'))**2).sum(1);top=np.lexsort((r['id'],exact))[:10];return float(np.isin(r['id'][top],gt[qi,:10]).mean())
 def check(got,score,k):assert np.array_equal(np.sort(got),np.sort(np.lexsort((np.arange(len(score)),score))[:k]))
 weakblock=cp.asarray(packed['pq8x4'])
 for W in (60000,100000,200000):
  wi,ws,wt=bench(runner(weakblock,'pq8x4',W),flush);check(wi,ws,W);trace['weak_'+str(W)+'_positions']=wi;trace['weak_'+str(W)+'_code_addresses']=codeaddr[wi];trace['weak_'+str(W)+'_raw_addresses']=addr[wi];wquality=quality(wi);ceiling=float(np.isin(gt[qi,:10],raw['id'][wi]).mean());wp=cp.asarray(wi);block6=cp.asarray(packed['pq8x6'][wi])
  for R in (10000,20000,30000):
   ri,rs,rt=bench(runner(block6,'pq8x6',R,wp),flush);check(ri,rs,R);pos=wi[ri];trace['w'+str(W)+'_r'+str(R)+'_raw_addresses']=addr[pos];trace['w'+str(W)+'_r'+str(R)+'_ids']=raw['id'][pos];rows.append(dict(qid=int(qi),mode='weak_then_sparse6',W=W,R=R,candidates=n,weak_timing=wt,rescore_timing=rt,weak_exact_recall=wquality,weak_membership_ceiling=ceiling,final_exact_recall=quality(pos),code_bytes=6*W))
 # Dense full selected-list code stream includes every routed6Bcode; separate compatible mode.
 block6=cp.asarray(packed['pq8x6']);trace['dense_code_addresses']=codeaddr
 for R in (10000,20000,30000):
  ri,rs,rt=bench(runner(block6,'pq8x6',R),flush);check(ri,rs,R);trace['dense_r'+str(R)+'_raw_addresses']=addr[ri];trace['dense_r'+str(R)+'_ids']=raw['id'][ri];rows.append(dict(qid=int(qi),mode='dense6',R=R,candidates=n,rescore_timing=rt,final_exact_recall=quality(ri),code_bytes=6*n))
 np.savez_compressed(O/('tiered_q'+str(qi)+'_trace.npz'),**trace)
 return rows
