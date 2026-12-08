"""Bounded existing hierarchicalPQ GPU cost control; only query-local child codes."""
from pathlib import Path
exec(Path('/home/kexin/ivf-shared-layout-2026-11-18/hierarchical_pq_pilot.py').read_text().split('query_ids=np.array')[0])
import cupy as cp
from radix_select_preallocated import RadixWorkspace
assert hashlib.sha256(children.tobytes()).hexdigest()==json.loads((O/'training_manifest.json').read_text())['child_sha256']
code=cp.RawModule(code=r'''
extern "C" __global__ void lut(const float*q,const float*cent,const float*book,float*table,int ks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=317*8*ks)return;int r=i/(8*ks),m=i/ks%8,k=i%ks;float s=0;for(int d=0;d<16;d++){float residual=q[m*16+d]-cent[r*128+m*16+d];float v=book[(m*ks+k)*16+d]-residual;s+=v*v;}table[i]=s;}
extern "C" __global__ void weakadc(const unsigned char*p,const int*route,const float*table,float*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float s=0;for(int m=0;m<8;m++){int par=(p[i*4+m/2]>>(4*(m%2)))&15;s+=table[(route[i]*8+m)*16+par];}out[i]=s;}}
extern "C" __global__ void childadc(const unsigned char*p,const unsigned char*c,const int*route,const int*positions,const float*table,float*out,int n,int indirect){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int pos=indirect?positions[i]:i;float s=0;for(int m=0;m<8;m++){int par=(p[pos*4+m/2]>>(4*(m%2)))&15;int child=(c[pos*2+m/4]>>(2*(m%4)))&3;s+=table[(route[pos]*8+m)*64+par*4+child];}out[i]=s;}}
extern "C" __global__ void gather(const int*a,const int*b,int*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=a[b[i]];}
''',options=('--fmad=false',));lut=code.get_function('lut');weakadc=code.get_function('weakadc');childadc=code.get_function('childadc');gather=code.get_function('gather');flush=cp.zeros(64*1024*1024,dtype='f4');results=[]
def bench(fn):
 fn();cp.cuda.Device().synchronize();pool=cp.cuda.MemoryPool();stream=cp.cuda.Stream(non_blocking=True)
 with cp.cuda.using_allocator(pool.malloc):
  with stream:stream.begin_capture();fn();graph=stream.end_capture()
 times=[]
 for rep in range(7):
  flush[:]+=1;cp.cuda.Stream.null.synchronize();a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);graph.launch(stream);b.record(stream);b.synchronize();times.append(float(cp.cuda.get_elapsed_time(a,b)))
 return dict(cuda_ms=times,median_ms=float(np.median(times)))
for qi in (2817,5097,6824,6215):
 query=q[qi].astype('f4');ds=[norm[h]-2*coarse[h]@query[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);residual=np.empty((n,128),'f4');pc=np.empty((n,4),'u1');vi=np.empty(n,'u4');exact=np.empty(n,'i4');address=np.empty(n,'i8');cent=np.concatenate((coarse[0,cells//1024],coarse[1,cells%1024]),axis=1)
 for j,c0 in enumerate(cells):
  c=int(c0);lo,hi=int(ends[j]),int(ends[j+1]);rr=records(c);v=rr['v'].astype('f4');residual[lo:hi]=v-cent[j];vi[lo:hi]=rr['id'];exact[lo:hi]=((v-query)**2).sum(1).astype('i4');pc[lo:hi]=codes4[c%2][int(starts[c%2][c//2]):int(starts[c%2][c//2])+len(rr)];address[lo:hi]=(c%2)*(1<<50)+int(offsets[c])*4096+np.arange(len(rr))*132
 pl=labels(pc);cl=np.empty((n,8),'u1')
 for sub in range(8):
  for par in range(16):
   ix=np.flatnonzero(pl[:,sub]==par)
   if len(ix):_,lab=indices[sub][par].search(np.ascontiguousarray(residual[ix,sub*16:sub*16+16]),1);cl[ix,sub]=lab[:,0]
 cc=np.zeros((n,2),'u1')
 for sub in range(8):cc[:,sub//4]|=cl[:,sub]<<(2*(sub%4))
 pdev=cp.asarray(pc);cdev=cp.asarray(cc);route=cp.asarray(np.repeat(np.arange(317,dtype='i4'),counts[cells]));qdev=cp.asarray(query);centdev=cp.asarray(cent);pb=cp.asarray(parent);cb=cp.asarray(children.reshape(8,64,16));wt=cp.empty((317,8,16),'f4');ht=cp.empty((317,8,64),'f4');wd=cp.empty(n,'f4');trace={}
 def make_table(book,table,ks):lut(((317*8*ks+255)//256,),(256,),(qdev,centdev,book,table,np.int32(ks)))
 def quality(pos):return float(np.isin(vi[pos[np.lexsort((vi[pos],exact[pos]))[:10]]],gt[qi,:10]).mean())
 for W in (60000,100000,200000):
  w=min(W,n);ww=RadixWorkspace(n,w)
  def weakfn():make_table(pb,wt,16);weakadc(((n+255)//256,),(256,),(pdev,route,wt,wd,np.int32(n)));ww(wd)
  weakcost=bench(weakfn);wpos=cp.asnumpy(ww.out,blocking=True).copy();wscore=cp.asnumpy(wd,blocking=True).copy();assert np.array_equal(np.sort(wpos),np.sort(np.lexsort((np.arange(n),wscore))[:w]));trace['weak'+str(W)+'_raw_addresses']=address[wpos]
  for K in (10000,20000,30000):
   k=min(K,w);sd=cp.empty(w,'f4');sw=RadixWorkspace(w,k);final=cp.empty(k,'i4')
   def finefn():make_table(cb,ht,64);childadc(((w+255)//256,),(256,),(pdev,cdev,route,ww.out,ht,sd,np.int32(w),np.int32(1)));sw(sd);gather(((k+255)//256,),(256,),(ww.out,sw.out,final,np.int32(k)))
   finecost=bench(finefn)
   def whole():weakfn();finefn()
   total=bench(whole);sp=cp.asnumpy(sw.out,blocking=True).copy();ss=cp.asnumpy(sd,blocking=True).copy();assert np.array_equal(np.sort(sp),np.sort(np.lexsort((np.arange(w),ss))[:k]));pos=cp.asnumpy(final,blocking=True).copy();assert np.array_equal(pos,wpos[sp]);trace['w'+str(W)+'_r'+str(K)+'_raw_addresses']=address[pos];results.append(dict(qid=qi,n=n,mode='cascade',W=W,R=K,weak=weakcost,refine_indexed_gather_adc_select=finecost,whole=total,strict_recall=quality(pos),weak_exact_recall=quality(wpos),weak_candidate_bytes=4*n,child_query_bytes=2*n,all_topR_checks=True))
 for K in (10000,20000,30000):
  dd=cp.empty(n,'f4');dw=RadixWorkspace(n,K)
  def densefn():make_table(cb,ht,64);childadc(((n+255)//256,),(256,),(pdev,cdev,route,ww.out,ht,dd,np.int32(n),np.int32(0)));dw(dd)
  cost=bench(densefn);pos=cp.asnumpy(dw.out,blocking=True).copy();score=cp.asnumpy(dd,blocking=True).copy();assert np.array_equal(np.sort(pos),np.sort(np.lexsort((np.arange(n),score))[:K]));trace['dense_r'+str(K)+'_raw_addresses']=address[pos];results.append(dict(qid=qi,n=n,mode='dense_hier6',R=K,whole=cost,strict_recall=quality(pos),all_topR_checks=True))
 np.savez_compressed(O/('native_q'+str(qi)+'_trace.npz'),**trace);(O/'gpu_diagnostic.json').write_text(json.dumps(dict(scope='4diagnosticqueries. Actualstored4Bparent + conditional2Bchild, only query-localGPUcodes;6GBcorpusbudget accounting NOTactualfullchildcorpusresidency. TimedGPU LUT+ADC+exactradix, sparsephase includes indexedgather ofbothcodes+route; routing,H2Dqueryprep,rawrefine excluded.256MiBflush outside eachmeasurement.',rows=results),indent=2));print('COMPLETE_QUERY',qi,flush=True)
print('COMPLETE',flush=True)
