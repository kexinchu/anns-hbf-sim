from pathlib import Path
p=Path(__file__).resolve().parent;s=(p/'gpu_full_resident.py').read_text()
s=s.replace("rows=[];prepared=[]",'''# Persistent cell counts, per-file record starts and file IDs: no Python per-cell query expansion.
hmeta=np.empty((len(counts),3),dtype=np.int64);hmeta[:,0]=counts
for fileid in (0,1):hmeta[fileid::2,1]=starts[fileid][:-1];hmeta[fileid::2,2]=fileid
gmeta=cp.asarray(hmeta);gcoarse=cp.asarray(centers);snap('persistent_cell_metadata')
prepare=cp.RawKernel(r\'\'\'
extern "C" __global__ void prepare(const long long*cells,const float*q,const long long*globalmeta,const float*coarse,long long*meta,float*qc){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<317){long long c=cells[i];meta[i*4]=globalmeta[c*3];meta[i*4+1]=globalmeta[c*3+1];meta[i*4+2]=globalmeta[c*3+2];meta[i*4+3]=0;}if(i<317*128){int r=i/128,j=i%128;long long c=cells[r];int part=j/64,cent=part?(c%1024):(c/1024);qc[i]=coarse[(part*1024+cent)*64+j%64];}if(i<128)qc[317*128+i]=q[i];}
\'\'\','prepare')
rows=[];prepared=[]''')
a=s.index(' t=time.perf_counter();nb=');b=s.index(' fn=make_fn();',a)
s=s[:a]+''' t=time.perf_counter();nb=(sizes+255)//256;nblocks=int(nb.sum());ss=np.array([starts[int(c)%2][int(c)//2] for c in cells],dtype='i8')
 input_bytes=317*8+128*4;pin=cp.cuda.alloc_pinned_memory(input_bytes);host=np.frombuffer(pin,dtype='u1',count=input_bytes);host[:317*8].view('i8')[:]=cells;host[317*8:].view('f4')[:]=z;din=cp.empty(input_bytes,dtype='u1');metadata_ms=(time.perf_counter()-t)*1000
 def make_fn(din=din,host=host,n=n,nblocks=nblocks):
  def fn():
   cp.cuda.runtime.memcpyAsync(din.data.ptr,host.ctypes.data,host.nbytes,cp.cuda.runtime.memcpyHostToDevice,cp.cuda.get_current_stream().ptr)
   meta=cp.empty((317,4),dtype='i8');qc=cp.empty((318,128),dtype='f4');prepare(((317*128+255)//256,),(256,),(din[:317*8].view('i8'),din[317*8:].view('f4'),gmeta,gcoarse,meta,qc));meta[:,3]=cp.cumsum(meta[:,0],dtype=cp.int64)-meta[:,0];prefix=cp.cumsum((meta[:,0]+255)//256,dtype=cp.int32);rq=(qc[-1]-qc[:-1]).reshape(-1,8,1,16);table=((book[None]-rq)**2).sum(3);dist=cp.empty(n,dtype='f4');kernel((nblocks,),(256,),(dev[0],dev[1],meta,prefix,table,dist,np.int32(a.bits),np.int32(a.bits),np.int32(1<<a.bits)));return select(dist,a.width),dist
  return fn
''' + s[b:]
s=s.replace('metadata_bytes=sum(x.nbytes for x in uploads)','metadata_bytes=input_bytes')
s=s.replace('prepared.append((qi,graph,stream,output,args))','prepared.append((qi,graph,stream,output,(din,host,pin)))')
s=s.replace("'gpu_full_resident_'+str(a.bits)","'gpu_full_resident_v3_'+str(a.bits)")
s=s.replace('smallcellmetadata build/upload reported separately; blockroutingprefix inside graph','hostroute/query packing reported separately; actual3KBpinnedH2D+cellmetagather+centroidgather+blockroutingprefix INCLUDED inside graph; persistentcellmetadata24MiB')
(p/'gpu_full_resident_v3.py').write_text(s)
