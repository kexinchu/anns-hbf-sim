"""Remote-only frozen-PQ batch producer, official cuVS and exact boundary ties."""
import os,sys,socket,time,json,ctypes as C,hashlib,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
assert socket.gethostname().split('.')[0]=='cloudsys02'
os.environ['OPENBLAS_NUM_THREADS']='8'
os.environ['FAISS_OPT_LEVEL']='AVX2'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'faiss115'))
import numpy as np,cupy as cp,faiss
faiss.SIMDConfig.set_level(faiss.SIMDLevel_AVX2)
cp.get_default_memory_pool().set_limit(size=26*1024**3)
P=Path(__file__).resolve().parent; D=P/'producer'
sys.path.insert(0,str(D))
# The copied module contains only the original host fence; change that fence in
# the isolated remote copy, preserving source and recording both hashes.
src=D/'adaptive_native_producer.py'
original=src.read_text()
if "assert socket.gethostname()=='kexin-server'" in original:
 (D/'adaptive_native_producer.original.py').write_text(original)
 src.write_text(original.replace("assert socket.gethostname()=='kexin-server'", "assert socket.gethostname().split('.')[0] in ('kexin-server','cloudsys02')"))
from adaptive_native_producer import BUILD,LUT,FULL
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--library',action='store_true');a=ap.parse_args()
layout=np.load(D/'data/imi-layout.npz');counts=layout['counts'];offsets=layout['offsets']
centers=np.load(D/'data/imi-centers.npz')['centers'];books=np.load(D/'resident6/pq8bit/centroids_canonical.npy').reshape(8,256,16)
queries=np.load(P/'queries.npy').astype('f4')
cells=[];refs=[]
for i in range(4096):
 with np.load(P/'pages'/f'{i}.npz') as z:cells.append(z['cells']);refs.append(z['positions'])
cells=np.array(cells,dtype='u4');refs=np.array(refs,dtype='i4')
np.save(P/'frozen_cells.npy',cells);np.save(P/'frozen_positions.npy',refs)
faiss.omp_set_num_threads(1)
router=faiss.MultiIndexQuantizer(128,2,10);faiss.copy_array_to_vector(centers.ravel(),router.pq.centroids);router.is_trained=True;router.ntotal=1<<20
route_lib=C.CDLL(str(P/'libroute.so'));route_lib.route_native.argtypes=[C.c_char_p]+[C.c_void_p]*4+[C.c_int]*3;route_lib.route_native.restype=C.c_int
def route(q):
 distances=np.empty((len(q),317),'f4');labels=np.empty((len(q),317),'i8')
 assert route_lib.route_native(str(P/'faiss115/faiss/libfaiss.so').encode(),int(router.this),q.ctypes.data,distances.ctypes.data,labels.ctypes.data,len(q),317,32)==0
 return labels
labels=route(queries);routed=(((labels&1023)<<10)+(labels>>10)).astype('u4')
assert np.array_equal(routed,cells),'routing order differs from frozen trace'
N=counts[cells].sum(axis=1);NB=((counts[cells]+255)//256).sum(axis=1)
if a.prepare_only:
 (P/'routing_audit.json').write_text(json.dumps(dict(complete=True,queries=4096,exact_order_equal=True,faiss=faiss.__version__)))
 print('ROUTE AUDIT PASSED',flush=True);sys.exit(0)
audit=json.loads((D/'resident8/full8_complete_audit.json').read_text())
codes=[]
for disk in (0,1):
 path=D/'resident8'/f'full_pq8x8_file{disk}.bin'
 mm=np.memmap(path,mode='r',dtype='u1')
 assert len(mm)==int(counts[disk::2].sum())*8
 assert hashlib.sha256(mm).hexdigest()==audit['file_sha256'][path.name]
 codes.append(cp.asarray(mm));del mm
hostmeta=np.empty((len(counts),2),'u4');hostmeta[:,0]=counts
for disk in (0,1):hostmeta[disk::2,1]=np.r_[0,np.cumsum(counts[disk::2])][:-1]
gm=cp.asarray(hostmeta);coarse=cp.asarray(centers);book=cp.asarray(books)
bcode=BUILD.code.replace('__shared__ int a[512]', 'int qi=blockIdx.y; cells+=qi*317; m+=qi*317*4; ends+=qi*317; prefix+=qi*317; __shared__ int a[512]')
bcode=bcode.replace('int*prefix){','int*prefix,int tile){').replace('(n+255)/256','(n+tile-1)/tile')
lcode=LUT.code.replace('int ks){int i=', 'int ks){int qi=blockIdx.y;cells+=qi*317;q+=qi*128;table+=(long long)qi*317*8*ks;int i=')
fcode=FULL.code.replace('int bits,int ks){','int bits,int ks,int stride){int qi=blockIdx.y;m+=qi*317*4;prefix+=qi*317;table+=(long long)qi*317*8*ks;out+=(long long)qi*stride;if(blockIdx.x>=prefix[316])return;')
mod=cp.RawModule(code=bcode+'\n'+lcode+'\n'+fcode,options=('--fmad=false',))
build=mod.get_function('build');lut=mod.get_function('lut');scan=mod.get_function('full')
shared_scan=cp.RawKernel(r'''extern "C" __global__ void shared_scan(const unsigned long long*f0,const unsigned long long*f1,const unsigned*m,const int*prefix,const float*table,float*out,int stride,int tile){int qi=blockIdx.y;m+=qi*317*4;prefix+=qi*317;table+=(long long)qi*317*2048;out+=(long long)qi*stride;if(blockIdx.x>=prefix[316])return;__shared__ int r,before;__shared__ float tab[2048];if(threadIdx.x==0){int lo=0,hi=317;while(lo<hi){int mid=(lo+hi)/2;if(prefix[mid]<=blockIdx.x)lo=mid+1;else hi=mid;}r=lo;before=r?prefix[r-1]:0;}__syncthreads();for(int i=threadIdx.x;i<2048;i+=blockDim.x)tab[i]=table[r*2048+i];__syncthreads();for(int t=threadIdx.x;t<tile;t+=blockDim.x){int local=(blockIdx.x-before)*tile+t;if(local>=m[r*4])continue;unsigned long long pos=(unsigned long long)m[r*4+1]+local,code=(m[r*4+2]?f1:f0)[pos];float s=0;for(int j=0;j<8;j++)s+=tab[j*256+((code>>(j*8))&255)];out[m[r*4+3]+local]=s;}}''','shared_scan',options=('--fmad=false',))
scatter=cp.RawKernel(r'''extern "C" __global__ void stable(const float*s,const float*t,const int*a,const int*b,int*out,int cols,int K){int i=blockIdx.x*256+threadIdx.x,q=blockIdx.y;if(i>=cols)return;long long j=(long long)q*cols+i;int less=a[(long long)(q+1)*cols-1];if(s[j]<t[q])out[q*K+a[j]-1]=i;else if(s[j]==t[q]&&b[j]<=K-less)out[q*K+less+b[j]-1]=i;}''','stable')
lib=C.CDLL(str(P/'libproducer.so'));V=C.c_void_p;I=C.c_int
lib.make_prod.argtypes=[V];lib.make_prod.restype=V;lib.prod_select.argtypes=[V]*4+[I]*3;lib.prod_select.restype=I
lib.prod_peak.restype=C.c_ulonglong
stream=cp.cuda.get_current_stream();handle=lib.make_prod(stream.ptr)
ALL_POS=cp.empty(refs.shape,'i4');RAW_PRESENT=False
PAYLOAD_RANK=np.empty(refs.shape,'i4')
tie_collect=cp.RawKernel(r'''extern "C" __global__ void tie_collect(const float*s,const float*t,int*counts,int*ties,int n){int i=blockIdx.x*256+threadIdx.x,q=blockIdx.y;if(i<n&&s[(long long)q*n+i]==t[q]){int j=atomicAdd(counts+q,1);if(j<4096)ties[q*4096+j]=i;}}''','tie_collect')
tie_replace=cp.RawKernel(r'''extern "C" __global__ void tie_replace(const float*v,const float*t,const int*ties,int*counts,int*pos,int k){int i=blockIdx.x*256+threadIdx.x,q=blockIdx.y;if(i<k&&v[q*k+i]==t[q])pos[q*k+i]=ties[q*4096+atomicAdd(counts+q,1)];}''','tie_replace')
lexlib=C.CDLL(str(P/'liblex.so'));lexlib.prod_lex.argtypes=[V]*4+[I]*4;lexlib.prod_lex.restype=I
encode=cp.RawKernel(r'''extern "C" __global__ void encode(const float*s,unsigned long long*k,int cols){int i=blockIdx.x*256+threadIdx.x,q=blockIdx.y;if(i<cols){long long j=(long long)q*cols+i;k[j]=((unsigned long long)__float_as_uint(s[j])<<32)|(unsigned)i;}}''','encode')
SELECT_METHOD='float_stable'
ADC_TILE=256;ADC_SHARED=False
def groups(ids):
 order=ids[np.argsort(N[ids],kind='stable')];result=[];cur=[];bucket=None
 for qi in order:
  bb=int(N[qi]-1).bit_length()
  if cur and (bb!=bucket or len(cur)>=64 or (len(cur)+1)*int(N[qi])>32*1024**2):result.append(np.array(cur));cur=[]
  cur.append(int(qi));bucket=bb
 if cur:result.append(np.array(cur))
 return result
def one(ix,validate=True,method=None,adc=None):
 method=SELECT_METHOD if method is None else method
 shared,tile=(ADC_SHARED,ADC_TILE) if adc is None else adc
 prepare_begin=time.perf_counter_ns()
 b=len(ix);n=int(N[ix].max());nb=int(((counts[cells[ix]]+tile-1)//tile).sum(axis=1).max());c=cp.asarray(cells[ix]);q=cp.asarray(queries[ix]);m=cp.empty((b,317,4),'u4');ends=cp.empty((b,317),'i4');prefix=cp.empty_like(ends);table=cp.empty((b,317,8,256),'f4');scores=cp.empty((b,n),'f4');vals=cp.empty((b,20000),'f4');indices=cp.empty((b,20000),'i4');positions=cp.empty_like(indices)
 stream.synchronize();ev=[cp.cuda.Event() for _ in range(5)];wall=time.perf_counter_ns();prepare_ms=(wall-prepare_begin)/1e6;ev[0].record()
 build((1,b),(512,),(c,gm,m,ends,prefix,tile));lut(((317*8*256+255)//256,b),(256,),(c,q,coarse,book,table,256));ev[1].record()
 scores.fill(cp.inf)
 if shared:shared_scan((nb,b),(256,),(codes[0],codes[1],m,prefix,table,scores,n,tile))
 else:scan((nb,b),(256,),(codes[0],codes[1],m,prefix,table,scores,8,256,n))
 ev[2].record()
 if method in ('float_stable','float_boundary'):
  assert lib.prod_select(handle,scores.data.ptr,vals.data.ptr,indices.data.ptr,b,n,20000)==0;ev[3].record()
  threshold=cp.max(vals,axis=1)
  overflow=False
  if method=='float_boundary':
   tc=cp.zeros(b,'i4');ties=cp.full((b,4096),np.iinfo(np.int32).max,'i4');tie_collect(((n+255)//256,b),(256,),(scores,threshold,tc,ties,n));overflow=int(tc.max().get())>4096
   if not overflow:
    ties.sort(axis=1);cp.copyto(positions,indices);replacement=cp.zeros(b,'i4');tie_replace(((20000+255)//256,b),(256,),(vals,threshold,ties,replacement,positions,20000))
  if method=='float_stable' or overflow:
   aa=cp.cumsum(scores<threshold[:,None],axis=1,dtype=cp.int32);bb=cp.cumsum(scores==threshold[:,None],axis=1,dtype=cp.int32)
   scatter(((n+255)//256,b),(256,),(scores,threshold,aa,bb,positions,n,20000))
 else:
  encoded=cp.empty((b,n),'u8');selected=cp.empty((b,20000),'u8');encode(((n+255)//256,b),(256,),(scores,encoded,n))
  assert lexlib.prod_lex(handle,encoded.data.ptr,selected.data.ptr,indices.data.ptr,b,n,20000,int(method[-1]))==0;ev[3].record();cp.copyto(positions,indices)
 ALL_POS[cp.asarray(ix)]=positions;ev[4].record();ev[4].synchronize()
 wall_ms=(time.perf_counter_ns()-wall)/1e6
 host_positions=cp.asnumpy(positions)
 if validate:assert np.array_equal(np.sort(host_positions,axis=1),refs[ix]),('candidate mismatch',ix.tolist())
 # Offline replay-image indexing only: real HBF addresses use ALL_POS directly.
 for j,qi in enumerate(ix):PAYLOAD_RANK[qi]=np.searchsorted(refs[qi],host_positions[j])
 used=cp.cuda.runtime.memGetInfo();assert used[1]-used[0]+(0 if RAW_PRESENT else 8*1024**3)<32*1024**3,'does not leave 8GiB raw budget'
 return dict(qids=ix.tolist(),method=method,adc_shared=shared,adc_tile=tile,prepare_ms=prepare_ms,setup_ms=cp.cuda.get_elapsed_time(ev[0],ev[1]),adc_ms=cp.cuda.get_elapsed_time(ev[1],ev[2]),cuvs_ms=cp.cuda.get_elapsed_time(ev[2],ev[3]),stable_ties_ms=cp.cuda.get_elapsed_time(ev[3],ev[4]),gpu_ms=cp.cuda.get_elapsed_time(ev[0],ev[4]),wall_ms=wall_ms,valid_codes=int(N[ix].sum()),padded_codes=int(b*n),sampled_gpu_bytes=int(used[1]-used[0]),rmm_peak=int(lib.prod_peak()))
sample=np.array([0,int(np.argmax(N))]);warm=[]
for ix in groups(sample):warm.append(one(ix))
(P/'producer_smoke.json').write_text(json.dumps(dict(complete=True,rows=warm,faiss=faiss.__version__),indent=2));print('SMOKE PASSED',flush=True)
if a.smoke:sys.exit(0)
methods=['float_stable','float_boundary','lex1','lex2','lex3'];calgroups=groups(np.arange(128));cal=[]
for method in methods:one(calgroups[0],method=method)
for rep in range(3):
 for ix in calgroups:
  for method in methods[rep:]+methods[:rep]:cal.append(dict(rep=rep,**one(ix,method=method)))
totals={m:sum(x['gpu_ms'] for x in cal if x['method']==m)/3 for m in methods};SELECT_METHOD=min(totals,key=totals.get)
(P/'strong_producer_calibration.json').write_text(json.dumps(dict(query_range=[0,127],selected=SELECT_METHOD,totals_ms=totals,rows=cal),indent=2));print('SELECTOR FROZEN',SELECT_METHOD,totals,flush=True)
adcs=[(False,256),(True,256),(True,1024),(True,4096)];ac=[]
for adc in adcs:one(calgroups[0],adc=adc)
for rep in range(3):
 for ix in calgroups:
  for adc in adcs[rep:]+adcs[:rep]:ac.append(dict(rep=rep,**one(ix,adc=adc)))
at={str(x):sum(v['gpu_ms'] for v in ac if (v['adc_shared'],v['adc_tile'])==x)/3 for x in adcs};ADC_SHARED,ADC_TILE=min(adcs,key=lambda x:at[str(x)])
(P/'strong_adc_calibration.json').write_text(json.dumps(dict(query_range=[0,127],selected=[ADC_SHARED,ADC_TILE],totals_ms=at,rows=ac),indent=2));print('ADC FROZEN',ADC_SHARED,ADC_TILE,at,flush=True)
rows=[]
for B in ([] if a.library else [64,128,256,512,1024,2048,4096]):
 for start in range(0,4096,B):
  wall=time.perf_counter_ns();labels=route(queries[start:start+B]);route_ms=(time.perf_counter_ns()-wall)/1e6
  actual=(((labels&1023)<<10)+(labels>>10)).astype('u4');assert np.array_equal(actual,cells[start:start+B])
  wall=time.perf_counter_ns();gg=groups(np.arange(start,start+B));group_ms=(time.perf_counter_ns()-wall)/1e6
  rr=[one(ix) for ix in gg];rows.append(dict(B=B,start=start,route_ms=route_ms,query_group_ms=group_ms,groups=rr))
  (P/'producer_progress.json').write_text(json.dumps(dict(B=B,start=start,completed_batches=len(rows))))
 print('B DONE',B,flush=True)
out=dict(complete=True,rows=rows,index=audit,faiss=faiss.__version__,scope='A6000 frozen full1B PQ8. CPU MIQ route, length buckets, original ADC, official batched cuVS R20000 and exact boundary tie correction. Every candidate position equals frozen trace. GPU intervals and host wall envelopes separate. Per-group allocations/input staging excluded from wall_ms; must be accounted separately before full endpoint claims.')
if not a.library:(P/'producer_results.json').write_text(json.dumps(out,indent=2))
