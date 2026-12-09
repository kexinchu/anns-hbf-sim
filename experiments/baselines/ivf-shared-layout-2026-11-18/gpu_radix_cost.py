"""Query-local CUDA cost probe; corpus residency and host encoding are not timed serving."""
import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,time,os
import numpy as np
import cupy as cp
import faiss
from radix_select import select
adc=cp.RawKernel(r'''
extern "C" __global__ void adc(const unsigned char* code,const int* route,
const float* table,float* result,int n,int bits,int bytes,int ksub){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 float sum=0;
 for(int m=0;m<8;m++){
  int bit=m*bits,byte=bit/8,shift=bit%8;
  int label=code[i*bytes+byte]>>shift;
  if(shift+bits>8)label|=code[i*bytes+byte+1]<<(8-shift);
  label&=(1<<bits)-1;
  sum+=table[(route[i]*8+m)*ksub+label];
 }
 result[i]=sum;
}''','adc')
faiss.omp_set_num_threads(6)
r=Path('/data/bigann1b-gate');out=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');centers=np.load(r/'imi-centers.npz')['centers'];meta=np.load(r/'imi-layout.npz');counts,offsets=meta['counts'],meta['offsets'];norm=(centers**2).sum(2);q=np.memmap(r/'query.bin','u1','r',offset=8,shape=(10000,128));files=[open(r/'imi-runs/cells.bin','rb'),open(Path.home()/'bigann1b-imi-runs/cells.bin','rb')];rec=np.dtype([('id','<u4'),('v','u1',128)])
old=faiss.ProductQuantizer(128,8,4);faiss.copy_array_to_vector(np.load(r/'residual-filter-subcenters.npy').ravel(),old.centroids);models={'pq8x4':(old,50000),'pq8x6':(faiss.read_ProductQuantizer(str(out/'pq8x6.faiss')),20000)}
flush=cp.zeros(64*1024*1024,dtype='f4');results=[]
for qi in np.random.default_rng(20261118).permutation(np.arange(2000,10000))[:4]:
 z=q[qi].astype('f4');ds=[norm[j]-2*centers[j]@z[j*64:j*64+64] for j in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];route_centers=np.concatenate((centers[0,cells//1024],centers[1,cells%1024]),axis=1);codes={k:[] for k in models}
 for c in cells:
  n=int(counts[c]);v=np.frombuffer(os.pread(files[c%2].fileno(),n*132,int(offsets[c])*4096),dtype=rec)['v'].astype('f4');v-=np.concatenate((centers[0,c//1024],centers[1,c%1024]))
  for key,(pq,_) in models.items():codes[key].append(pq.compute_codes(v))
 for key,(pq,k) in models.items():
  cp.get_default_memory_pool().free_all_blocks();chunks=[cp.asarray(c) for c in codes[key]];sub=cp.asarray(faiss.vector_to_array(pq.centroids).reshape(pq.M,pq.ksub,pq.dsub));routes=cp.asarray(route_centers);query=cp.asarray(z);ns=cp.asarray(counts[cells]);route_fixed=cp.asarray(np.repeat(np.arange(len(cells),dtype='i4'),counts[cells]));packed=cp.concatenate(chunks);times=[]
  def run():
   block=packed.copy();rq=(query-routes).reshape(-1,pq.M,1,pq.dsub);table=((sub[None]-rq)**2).sum(3);route=route_fixed;dist=cp.zeros(len(block),'f4')
   adc(((len(block)+255)//256,),(256,),(block,route,table,dist,np.int32(len(block)),np.int32(pq.nbits),np.int32(pq.code_size),np.int32(pq.ksub)))
   return select(dist,k),dist
  warm,score=run();cp.cuda.Stream.null.synchronize();hs=cp.asnumpy(score);got=cp.asnumpy(warm);ref=np.lexsort((np.arange(len(hs)),hs))[:k];assert np.array_equal(np.sort(got),np.sort(ref));assert np.isfinite(hs).all() and (hs>=0).all();print("VALIDATED",int(qi),key,len(hs),k,flush=True)
  stream=cp.cuda.Stream(non_blocking=True)
  with stream:
   stream.begin_capture();selected=run();graph=stream.end_capture()
  for repeat in range(7):
   flush+=1;cp.cuda.Stream.null.synchronize();start=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();start.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(start,end)),wall_ms=(time.perf_counter()-wall)*1000))
  final_ids=cp.asnumpy(selected[0]);final_scores=cp.asnumpy(selected[1]);assert np.array_equal(final_scores,hs);assert np.array_equal(np.sort(final_ids),np.sort(ref));print("GRAPH_VALIDATED",int(qi),key,flush=True)
  results.append(dict(qid=int(qi),codec=key,k=k,candidates=int(counts[cells].sum()),times=times,pool_used=cp.get_default_memory_pool().used_bytes(),pool_total=cp.get_default_memory_pool().total_bytes()));del chunks,sub,routes,query,ns,selected
 (out/'gpu_radix_cost.json').write_text(json.dumps(dict(scope='query-local resident arrays,256MiB cache flush; no corpusresident allocation, hostencoding and route expansion excluded; gather+LUT+fusedADC+exact radix threshold+stable tie selection included',rows=results),indent=2));print(qi,flush=True)
