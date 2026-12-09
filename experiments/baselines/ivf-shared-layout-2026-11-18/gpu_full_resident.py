"""Actual whole-corpus GPU code residency; global-address fused ADC, exact radix topR."""
from pathlib import Path
import argparse,json,time,hashlib,socket
import numpy as np,cupy as cp,faiss
from radix_select import select
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[4,6],required=True);p.add_argument('--width',type=int,required=True);a=p.parse_args();B=Path('/data/bigann1b-gate');O=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');faiss.omp_set_num_threads(2)
if a.bits==6:assert json.loads((O/'full_pq8x6_complete.json').read_text())['complete']
layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
paths=[B/'imi-runs/residual-filter.bin',Path('/home/kexin/bigann1b-imi-runs/residual-filter.bin')] if a.bits==4 else [O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];raw=[np.memmap(f,'u1','r') for f in rawpaths];record=np.dtype([('id','<u4'),('v','u1',128)])
books=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16) if a.bits==4 else faiss.vector_to_array(faiss.read_ProductQuantizer(str(O/'pq8x6.faiss')).centroids).reshape(8,64,16)
queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100))
cp.cuda.Device().synchronize();free,total=cp.cuda.runtime.memGetInfo();assert free>sum(f.stat().st_size for f in paths)+1024**3
ledger=[]
def snap(label):
 f,t=cp.cuda.runtime.memGetInfo();ledger.append(dict(label=label,free_bytes=int(f),total_bytes=int(t),pool_used=cp.get_default_memory_pool().used_bytes(),pool_total=cp.get_default_memory_pool().total_bytes()))
snap('before_corpus');dev=[];maps=[];load=[]
for d,f in enumerate(paths):
 assert f.stat().st_size==int(starts[d][-1])*a.bits
 mm=np.memmap(f,'u1','r');maps.append(mm);t=time.perf_counter();v=cp.asarray(mm);cp.cuda.Device().synchronize();dev.append(v);load.append(time.perf_counter()-t);snap('loaded_file'+str(d))
flush=cp.zeros(64*1024*1024,dtype='f4');book=cp.asarray(books)
kernel=cp.RawKernel(r'''
extern "C" __global__ void globaladc(const unsigned char*f0,const unsigned char*f1,const long long*meta,const int*prefix,const float*table,float*out,int bits,int bytes,int ks){__shared__ int r,before;if(threadIdx.x==0){int l=0,h=317;while(l<h){int m=(l+h)/2;if(prefix[m]<=blockIdx.x)l=m+1;else h=m;}r=l;before=r?prefix[r-1]:0;}__syncthreads();int local=(blockIdx.x-before)*256+threadIdx.x;if(local>=meta[r*4])return;long long pos=meta[r*4+1]+local;const unsigned char*p=(meta[r*4+2]?f1:f0)+pos*bytes;float s=0;for(int m=0;m<8;m++){int bit=m*bits,byte=bit/8,shift=bit%8;int v=p[byte]>>shift;if(shift+bits>8)v|=p[byte+1]<<(8-shift);v&=(1<<bits)-1;s+=table[(r*8+m)*ks+v];}out[meta[r*4+3]+local]=s;}
''','globaladc')
rows=[];prepared=[]
for qi in (2817,5097,6824,6215):
 # Common boundary: CPU coarse routing known. Route selection excluded, metadata build/upload reported separately.
 z=queries[qi].astype('f4');ds=[norm[h]-2*centers[h]@z[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];sizes=counts[cells];ends=np.r_[0,np.cumsum(sizes)];n=int(ends[-1]);cpu_cent=np.concatenate((centers[0,cells//1024],centers[1,cells%1024]),axis=1)
 t=time.perf_counter();nb=(sizes+255)//256;nblocks=int(nb.sum());ss=np.array([starts[int(c)%2][int(c)//2] for c in cells],dtype=np.int64);uploads=[np.ascontiguousarray(np.stack((sizes,ss,cells%2,ends[:-1]),axis=1),dtype=np.int64),np.ascontiguousarray(np.vstack((cpu_cent,z)),dtype=np.float32)];args=[cp.asarray(x) for x in uploads];cp.cuda.Device().synchronize();metadata_ms=(time.perf_counter()-t)*1000
 def make_fn(args=args,n=n,nblocks=nblocks):
  def fn():
   meta,qc=args;prefix=cp.cumsum((meta[:,0]+255)//256,dtype=cp.int32);rq=(qc[-1]-qc[:-1]).reshape(-1,8,1,16);table=((book[None]-rq)**2).sum(3);dist=cp.empty(n,dtype=np.float32);kernel((nblocks,),(256,),(dev[0],dev[1],meta,prefix,table,dist,np.int32(a.bits),np.int32(a.bits),np.int32(1<<a.bits)));return select(dist,a.width),dist
  return fn
 fn=make_fn();fn();cp.cuda.Device().synchronize();stream=cp.cuda.Stream(non_blocking=True)
 with stream:stream.begin_capture();output=fn();graph=stream.end_capture()
 times=[]
 for rep in range(7):
  flush+=1;cp.cuda.Stream.null.synchronize();begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();begin.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),wall_ms=(time.perf_counter()-wall)*1000))
 got=cp.asnumpy(output[0]);scores=cp.asnumpy(output[1]);ref=np.lexsort((np.arange(n),scores))[:a.width];assert np.array_equal(np.sort(got),np.sort(ref));assert np.isfinite(scores).all() and (scores>=0).all()
 # CPU ADC reads the identical actual full files; numerical agreement and selection overlap recorded.
 cpu_scores=np.empty(n,dtype='f4')
 for j,c in enumerate(cells):
  code=maps[int(c)%2].reshape(-1,a.bits)[int(ss[j]):int(ss[j])+int(sizes[j])];qr=(z-cpu_cent[j]).reshape(8,16);table=((books-qr[:,None,:])**2).sum(2);s=np.zeros(len(code),'f4')
  for m in range(8):
   bit=m*a.bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+a.bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   label&=(1<<a.bits)-1;s+=table[m,label]
  cpu_scores[ends[j]:ends[j+1]]=s
 cpu_top=np.lexsort((np.arange(n),cpu_scores))[:a.width]
 def exact_quality(pos):
  j=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[j];rid=np.empty(len(pos),'u4');ex=np.empty(len(pos),'i4')
  for jj in np.unique(j):
   mask=j==jj;c=int(cells[jj]);off=int(offsets[c])*4096;rec=raw[c%2][off:off+int(counts[c])*132].view(record)[local[mask]];rid[mask]=rec['id'];ex[mask]=((rec['v'].astype('i4')-z.astype('i4'))**2).sum(1)
  top=np.lexsort((rid,ex))[:10];return float(np.isin(rid[top],gt[qi,:10]).mean())
 row=dict(qid=qi,candidates=n,cold_query_graph_times=times,metadata_build_upload_ms=metadata_ms,metadata_bytes=sum(x.nbytes for x in uploads),cpu_gpu_score_max_abs=float(np.abs(cpu_scores-scores).max()),cpu_gpu_topR_overlap=float(np.isin(got,cpu_top).mean()),cpu_exact_recall=exact_quality(cpu_top),gpu_exact_recall=exact_quality(got),selection_matches_gpu_score_lexsort=True)
 rows.append(row);prepared.append((qi,graph,stream,output,args));snap('query'+str(qi)+'_retained');print(row,flush=True)
# Repeated real four-query order with no artificial flush. First pass distinguished from later passes.
sequence=[]
for repeat in range(4):
 for qi,graph,stream,output,args in prepared:
  begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();begin.record(stream);graph.launch(stream);end.record(stream);end.synchronize();sequence.append(dict(repeat=repeat,qid=qi,cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),wall_ms=(time.perf_counter()-wall)*1000))
snap('after_sequence');obj=dict(bits=a.bits,width=a.width,corpus_vectors=int(counts.sum()),actual_corpus_gpu_bytes=sum(v.nbytes for v in dev),code_files=[dict(path=str(f),bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in paths],load_seconds=load,ledger=ledger,rows=rows,sequence=sequence,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Full1B corpus codes allocated on GPU; fused direct globalcode gather/ADC+radixselection+LUT. Coarse routing,rawrefine,HBF excluded;smallcellmetadata build/upload reported separately; blockroutingprefix inside graph. Cold256MiBflush outside timing;four-query repeated sequence separately. Retainedgraphs and scratch included in ledger; memory snapshots not profilerpeak.')
(O/('gpu_full_resident_'+str(a.bits)+'b_r'+str(a.width)+'.json')).write_text(json.dumps(obj,indent=2));print('COMPLETE',flush=True)
