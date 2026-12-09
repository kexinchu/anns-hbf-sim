"""Actual whole-corpus GPU code residency; global-address fused ADC, exact radix topR."""
from pathlib import Path
import argparse,json,time,hashlib,socket
import numpy as np,cupy as cp,faiss
from radix_select import select
from radix_select_preallocated import RadixWorkspace
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('--bits',type=int,choices=[4,6],required=True);p.add_argument('--width',type=int,required=True);a=p.parse_args();B=Path('/data/bigann1b-gate');O=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');faiss.omp_set_num_threads(2)
if a.bits==6:assert json.loads((O/'full_pq8x6_complete.json').read_text())['complete']
layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];norm=(centers**2).sum(2);starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
paths=[B/'imi-runs/residual-filter.bin',Path('/home/kexin/bigann1b-imi-runs/residual-filter.bin')] if a.bits==4 else [O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
rawpaths=[B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')];raw=[np.memmap(f,'u1','r') for f in rawpaths];record=np.dtype([('id','<u4'),('v','u1',128)])
if a.bits==4:books=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16).copy()
else:
 pq_owner=faiss.read_ProductQuantizer(str(O/'pq8x6.faiss'));books=faiss.vector_to_array(pq_owner.centroids).reshape(8,64,16).copy()
 reference=json.loads((O/'pq_lifetime_audit.json').read_text())['reference_sha256'];assert hashlib.sha256(books.tobytes()).hexdigest()==reference
book_hash=hashlib.sha256(books.tobytes()).hexdigest()

queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100))
cp.cuda.Device().synchronize();free,total=cp.cuda.runtime.memGetInfo();assert free>sum(f.stat().st_size for f in paths)+1024**3
ledger=[];private_pools=[]
def snap(label):
 f,t=cp.cuda.runtime.memGetInfo();ledger.append(dict(label=label,free_bytes=int(f),total_bytes=int(t),pool_used=cp.get_default_memory_pool().used_bytes(),pool_total=cp.get_default_memory_pool().total_bytes(),graph_pools_reserved=sum(p.total_bytes() for p in private_pools)))
snap('before_corpus');dev=[];maps=[];load=[]
for d,f in enumerate(paths):
 assert f.stat().st_size==int(starts[d][-1])*a.bits
 mm=np.memmap(f,'u1','r');maps.append(mm);t=time.perf_counter();v=cp.asarray(mm);cp.cuda.Device().synchronize();dev.append(v);load.append(time.perf_counter()-t);snap('loaded_file'+str(d))
flush=cp.zeros(64*1024*1024,dtype='f4');book=cp.asarray(books);assert np.array_equal(cp.asnumpy(book,blocking=True),books)
kernel=cp.RawKernel(r'''
extern "C" __global__ void globaladc(const unsigned char*f0,const unsigned char*f1,const long long*meta,const int*prefix,const float*table,float*out,int bits,int bytes,int ks){__shared__ int r,before;if(threadIdx.x==0){int l=0,h=317;while(l<h){int m=(l+h)/2;if(prefix[m]<=blockIdx.x)l=m+1;else h=m;}r=l;before=r?prefix[r-1]:0;}__syncthreads();int local=(blockIdx.x-before)*256+threadIdx.x;if(local>=meta[r*4])return;long long pos=meta[r*4+1]+local;const unsigned char*p=(meta[r*4+2]?f1:f0)+pos*bytes;float s=0;for(int m=0;m<8;m++){int bit=m*bits,byte=bit/8,shift=bit%8;int v=p[byte]>>shift;if(shift+bits>8)v|=p[byte+1]<<(8-shift);v&=(1<<bits)-1;s+=table[(r*8+m)*ks+v];}out[meta[r*4+3]+local]=s;}
''','globaladc')
# Persistent cell counts, per-file record starts and file IDs: no Python per-cell query expansion.
hmeta=np.empty((len(counts),3),dtype=np.int64);hmeta[:,0]=counts
for fileid in (0,1):hmeta[fileid::2,1]=starts[fileid][:-1];hmeta[fileid::2,2]=fileid
gmeta=cp.asarray(hmeta);gcoarse=cp.asarray(centers);snap('persistent_cell_metadata')
build_meta=cp.RawKernel(r'''
extern "C" __global__ void build_meta(const long long*cells,const long long*globalmeta,long long*meta,int*prefix){__shared__ int count[512],blocks[512];int r=threadIdx.x,n=0;if(r<317){long long c=cells[r];n=globalmeta[c*3];meta[r*4]=n;meta[r*4+1]=globalmeta[c*3+1];meta[r*4+2]=globalmeta[c*3+2];}count[r]=n;blocks[r]=(n+255)/256;__syncthreads();for(int step=1;step<512;step*=2){int a=r>=step?count[r-step]:0,b=r>=step?blocks[r-step]:0;__syncthreads();count[r]+=a;blocks[r]+=b;__syncthreads();}if(r<317){meta[r*4+3]=count[r]-n;prefix[r]=blocks[r];}}
''','build_meta')
lut_kernel=cp.RawKernel(r'''
extern "C" __global__ void lut(const long long*cells,const float*q,const float*coarse,const float*book,float*table,int ks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=317*8*ks)return;int r=i/(8*ks),sub=i/ks%8,label=i%ks;long long c=cells[r];float sum=0;for(int j=0;j<16;j++){int dim=sub*16+j,part=dim/64,cent=part?(c%1024):(c/1024);float residual=q[dim]-coarse[(part*1024+cent)*64+dim%64];float d=book[(sub*ks+label)*16+j]-residual;sum+=d*d;}table[i]=sum;}
''','lut',options=('--fmad=false',))
rows=[];prepared=[]
for qi in np.random.default_rng(20261118).permutation(np.arange(2000))[:16]:
 qi=int(qi)
 # Common boundary: CPU coarse routing known. Route selection excluded, metadata build/upload reported separately.
 z=queries[qi].astype('f4');ds=[norm[h]-2*centers[h]@z[h*64:h*64+64] for h in (0,1)];cells=np.argpartition((ds[0][:,None]+ds[1][None,:]).ravel(),316)[:317];sizes=counts[cells];ends=np.r_[0,np.cumsum(sizes)];n=int(ends[-1]);cpu_cent=np.concatenate((centers[0,cells//1024],centers[1,cells%1024]),axis=1)
 t=time.perf_counter();nb=(sizes+255)//256;nblocks=int(nb.sum())
 input_bytes=317*8+128*4;pin=cp.cuda.alloc_pinned_memory(input_bytes);host=np.frombuffer(pin,dtype='u1',count=input_bytes);host[:317*8].view('i8')[:]=cells;host[317*8:].view('f4')[:]=z;din=cp.empty(input_bytes,dtype='u1');metadata_ms=(time.perf_counter()-t)*1000
 # All arrays referenced by captured kernels have explicit per-query ownership.
 workspace=dict(meta=cp.empty((317,4),dtype='i8'),prefix=cp.empty(317,dtype='i4'),table=cp.empty((317,8,1<<a.bits),dtype='f4'),dist=cp.empty(n,dtype='f4'),radix=RadixWorkspace(n,a.width),cells=din[:317*8].view('i8'),query=din[317*8:].view('f4'))
 def make_fn(din=din,host=host,n=n,nblocks=nblocks,w=workspace):
  def fn():
   cp.cuda.runtime.memcpyAsync(din.data.ptr,host.ctypes.data,host.nbytes,cp.cuda.runtime.memcpyHostToDevice,cp.cuda.get_current_stream().ptr)
   build_meta((1,),(512,),(w['cells'],gmeta,w['meta'],w['prefix']));lut_kernel(((317*8*(1<<a.bits)+255)//256,),(256,),(w['cells'],w['query'],gcoarse,book,w['table'],np.int32(1<<a.bits)));kernel((nblocks,),(256,),(dev[0],dev[1],w['meta'],w['prefix'],w['table'],w['dist'],np.int32(a.bits),np.int32(a.bits),np.int32(1<<a.bits)));return w['radix'](w['dist']),w['dist']
  return fn
 fn=make_fn();pool=cp.cuda.MemoryPool();private_pools.append(pool)
 with cp.cuda.using_allocator(pool.malloc):
  warm=fn();cp.cuda.Device().synchronize();warm_scores=cp.asnumpy(warm[1],blocking=True).copy();assert np.isfinite(warm_scores).all() and (warm_scores>=0).all();stream=cp.cuda.Stream(non_blocking=True)
  with stream:stream.begin_capture();output=fn();graph=stream.end_capture()

 times=[]
 for rep in range(7):
  flush+=1;cp.cuda.Stream.null.synchronize();begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();begin.record(stream);graph.launch(stream);end.record(stream);end.synchronize();times.append(dict(cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),wall_ms=(time.perf_counter()-wall)*1000))
 stream.synchronize();got=cp.asnumpy(output[0],stream=stream,blocking=True).copy();scores=cp.asnumpy(output[1],stream=stream,blocking=True).copy();assert np.array_equal(warm_scores,scores);scorehash=hashlib.sha256(scores.tobytes()).hexdigest();assert np.isfinite(scores).all() and (scores>=0).all();ref=np.lexsort((np.arange(n),scores))[:a.width];assert np.array_equal(np.sort(got),np.sort(ref))
 # CPU ADC reads the identical actual full files; numerical agreement and selection overlap recorded.
 cpu_scores=np.empty(n,dtype='f4')
 for j,c in enumerate(cells):
  code=maps[int(c)%2].reshape(-1,a.bits)[int(starts[int(c)%2][int(c)//2]):int(starts[int(c)%2][int(c)//2])+int(sizes[j])];qr=(z-cpu_cent[j]).reshape(8,16);table=((books-qr[:,None,:])**2).sum(2);s=np.zeros(len(code),'f4')
  for m in range(8):
   bit=m*a.bits;byte=bit//8;shift=bit%8;label=code[:,byte].astype('u2')>>shift
   if shift+a.bits>8:label|=code[:,byte+1].astype('u2')<<(8-shift)
   label&=(1<<a.bits)-1;s+=table[m,label]
  cpu_scores[ends[j]:ends[j+1]]=s
 assert np.allclose(cpu_scores,scores,rtol=1e-6,atol=.25)
 cellidx=np.searchsorted(ends,got,side='right')-1;selectedcells=cells[cellidx];rawaddresses=(selectedcells%2).astype('i8')*(1<<50)+offsets[selectedcells].astype('i8')*4096+(got-ends[cellidx])*132
 np.savez_compressed(O/('full_native_validation16_'+str(a.bits)+'b_r'+str(a.width)+'_q'+str(qi)+'.npz'),positions=got,raw_addresses=rawaddresses,cells=cells,ends=ends,query_id=qi)
 cpu_top=np.lexsort((np.arange(n),cpu_scores))[:a.width]
 def exact_quality(pos):
  j=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[j];rid=np.empty(len(pos),'u4');ex=np.empty(len(pos),'i4')
  for jj in np.unique(j):
   mask=j==jj;c=int(cells[jj]);off=int(offsets[c])*4096;rec=raw[c%2][off:off+int(counts[c])*132].view(record)[local[mask]];rid[mask]=rec['id'];ex[mask]=((rec['v'].astype('i4')-z.astype('i4'))**2).sum(1)
  top=np.lexsort((rid,ex))[:10];return float(np.isin(rid[top],gt[qi,:10]).mean())
 assert hashlib.sha256(scores.tobytes()).hexdigest()==scorehash
 row=dict(qid=qi,candidates=n,cold_query_graph_times=times,host_input_prepare_ms=metadata_ms,metadata_bytes=input_bytes,cpu_gpu_score_max_abs=float(np.abs(cpu_scores-scores).max()),cpu_gpu_topR_overlap=float(np.isin(got,cpu_top).mean()),cpu_exact_recall=exact_quality(cpu_top),gpu_exact_recall=exact_quality(got),selection_matches_gpu_score_lexsort=True,selected_sha256=hashlib.sha256(got.tobytes()).hexdigest(),scores_sha256=scorehash,warm_graph_scores_exact=True)
 rows.append(row);prepared.append((qi,graph,stream,output,(din,host,pin,workspace)));prepared[:]=prepared[-4:];snap('query'+str(qi)+'_retained');print(row,flush=True)
# Repeated real four-query order with no artificial flush. First pass distinguished from later passes.
sequence=[]
for repeat in range(4):
 for qi,graph,stream,output,args in prepared:
  begin=cp.cuda.Event();end=cp.cuda.Event();wall=time.perf_counter();begin.record(stream);graph.launch(stream);end.record(stream);end.synchronize();sequence.append(dict(repeat=repeat,qid=qi,cuda_ms=float(cp.cuda.get_elapsed_time(begin,end)),wall_ms=(time.perf_counter()-wall)*1000))
for row,entry in zip(rows[-len(prepared):],prepared):
 entry[2].synchronize();assert hashlib.sha256(cp.asnumpy(entry[3][0],stream=entry[2],blocking=True).copy().tobytes()).hexdigest()==row['selected_sha256'];assert hashlib.sha256(cp.asnumpy(entry[3][1],stream=entry[2],blocking=True).copy().tobytes()).hexdigest()==row['scores_sha256']
snap('after_sequence');obj=dict(query_selection="seed20261118 permutation of validation IDs0..1999 first16 frozen before measurements; sequence only final4 retained queries",codebook_sha256=book_hash,bits=a.bits,width=a.width,corpus_vectors=int(counts.sum()),actual_corpus_gpu_bytes=sum(v.nbytes for v in dev),code_files=[dict(path=str(f),bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in paths],load_seconds=load,ledger=ledger,rows=rows,sequence=sequence,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='V6 parallelcellprefix, ownedFAISSPQobject+centroidhashverified. Explicitpreallocatedarrays, fullwarm/graphscoreparity and sequencehashchecks. Full1B corpus codes allocated on GPU; fused direct globalcode gather/ADC+radixselection+LUT. Coarse routing,rawrefine,HBF excluded;hostroute/query packing reported separately; actual3KBpinnedH2D+cellmetagather+centroidgather+blockroutingprefix INCLUDED inside graph; persistentcellmetadata24MiB. Cold256MiBflush outside timing;four-query repeated sequence separately. Retainedgraphs and scratch included in ledger; private pergraph allocator pools retained for pointerlifetime; ledger includes them. Memory snapshots not profilerpeak.')
(O/('gpu_full_resident_validation16_'+str(a.bits)+'b_r'+str(a.width)+'.json')).write_text(json.dumps(obj,indent=2));print('COMPLETE',flush=True)
