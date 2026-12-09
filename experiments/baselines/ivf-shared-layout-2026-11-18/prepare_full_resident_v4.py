from pathlib import Path
p=Path(__file__).resolve().parent;s=(p/'gpu_full_resident_v3.py').read_text().replace('from radix_select import select','from radix_select import select\nfrom radix_select_preallocated import RadixWorkspace')
a=s.index('prepare=cp.RawKernel');b=s.index('rows=[];prepared=[]',a)
s=s[:a]+'''build_meta=cp.RawKernel(r\'\'\'
extern "C" __global__ void build_meta(const long long*cells,const long long*globalmeta,long long*meta,int*prefix){int end=0,blocks=0;for(int r=0;r<317;r++){long long c=cells[r],n=globalmeta[c*3];meta[r*4]=n;meta[r*4+1]=globalmeta[c*3+1];meta[r*4+2]=globalmeta[c*3+2];meta[r*4+3]=end;end+=n;blocks+=(n+255)/256;prefix[r]=blocks;}}
\'\'\','build_meta')
lut_kernel=cp.RawKernel(r\'\'\'
extern "C" __global__ void lut(const long long*cells,const float*q,const float*coarse,const float*book,float*table,int ks){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=317*8*ks)return;int r=i/(8*ks),sub=i/ks%8,label=i%ks;long long c=cells[r];float sum=0;for(int j=0;j<16;j++){int dim=sub*16+j,part=dim/64,cent=part?(c%1024):(c/1024);float residual=q[dim]-coarse[(part*1024+cent)*64+dim%64];float d=book[(sub*ks+label)*16+j]-residual;sum+=d*d;}table[i]=sum;}
\'\'\','lut',options=('--fmad=false',))
''' + s[b:]
a=s.index(' def make_fn(');b=s.index('\n times=[]',a)
s=s[:a]+''' # All arrays referenced by captured kernels have explicit per-query ownership.
 workspace=dict(meta=cp.empty((317,4),dtype='i8'),prefix=cp.empty(317,dtype='i4'),table=cp.empty((317,8,1<<a.bits),dtype='f4'),dist=cp.empty(n,dtype='f4'),radix=RadixWorkspace(n,a.width),cells=din[:317*8].view('i8'),query=din[317*8:].view('f4'))
 def make_fn(din=din,host=host,n=n,nblocks=nblocks,w=workspace):
  def fn():
   cp.cuda.runtime.memcpyAsync(din.data.ptr,host.ctypes.data,host.nbytes,cp.cuda.runtime.memcpyHostToDevice,cp.cuda.get_current_stream().ptr)
   build_meta((1,),(1,),(w['cells'],gmeta,w['meta'],w['prefix']));lut_kernel(((317*8*(1<<a.bits)+255)//256,),(256,),(w['cells'],w['query'],gcoarse,book,w['table'],np.int32(1<<a.bits)));kernel((nblocks,),(256,),(dev[0],dev[1],w['meta'],w['prefix'],w['table'],w['dist'],np.int32(a.bits),np.int32(a.bits),np.int32(1<<a.bits)));return w['radix'](w['dist']),w['dist']
  return fn
 fn=make_fn();pool=cp.cuda.MemoryPool();private_pools.append(pool)
 with cp.cuda.using_allocator(pool.malloc):
  warm=fn();cp.cuda.Device().synchronize();warm_scores=cp.asnumpy(warm[1],blocking=True).copy();assert np.isfinite(warm_scores).all() and (warm_scores>=0).all();stream=cp.cuda.Stream(non_blocking=True)
  with stream:stream.begin_capture();output=fn();graph=stream.end_capture()
''' + s[b:]
a=s.index(' got=cp.asnumpy');b=s.index(' # CPU ADC',a)
s=s[:a]+''' stream.synchronize();got=cp.asnumpy(output[0],stream=stream,blocking=True).copy();scores=cp.asnumpy(output[1],stream=stream,blocking=True).copy();assert np.array_equal(warm_scores,scores);scorehash=hashlib.sha256(scores.tobytes()).hexdigest();assert np.isfinite(scores).all() and (scores>=0).all();ref=np.lexsort((np.arange(n),scores))[:a.width];assert np.array_equal(np.sort(got),np.sort(ref))
''' + s[b:]
s=s.replace(' row=dict(qid=qi',' assert hashlib.sha256(scores.tobytes()).hexdigest()==scorehash\n row=dict(qid=qi')
s=s.replace("selected_sha256=hashlib.sha256(got.tobytes()).hexdigest()","selected_sha256=hashlib.sha256(got.tobytes()).hexdigest(),scores_sha256=scorehash,warm_graph_scores_exact=True")
s=s.replace('(din,host,pin)))','(din,host,pin,workspace)))')
s=s.replace("for row,entry in zip(rows,prepared):assert hashlib.sha256(cp.asnumpy(entry[3][0]).tobytes()).hexdigest()==row['selected_sha256']", "for row,entry in zip(rows,prepared):\n entry[2].synchronize();assert hashlib.sha256(cp.asnumpy(entry[3][0],stream=entry[2],blocking=True).copy().tobytes()).hexdigest()==row['selected_sha256'];assert hashlib.sha256(cp.asnumpy(entry[3][1],stream=entry[2],blocking=True).copy().tobytes()).hexdigest()==row['scores_sha256']")
s=s.replace('gpu_full_resident_v3_','gpu_full_resident_v4_')
s=s.replace('Full1B corpus codes allocated','V4 explicitpreallocatedarrays, fullwarm/graphscoreparity and sequencehashchecks. Full1B corpus codes allocated')
(p/'gpu_full_resident_v4.py').write_text(s)
