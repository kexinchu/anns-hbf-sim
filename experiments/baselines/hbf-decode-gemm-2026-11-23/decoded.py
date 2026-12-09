import os,sys,json,time,struct,ctypes as C,argparse,gc,hashlib
from pathlib import Path
import numpy as np,cupy as cp
P=Path(__file__).resolve().parent
_warm=cp.eye(4,dtype=cp.float32);_warm=_warm@_warm;cp.cuda.runtime.deviceSynchronize();del _warm
arg=argparse.ArgumentParser();arg.add_argument('--bits',type=int,default=6);arg.add_argument('--batch',type=int,default=2048);arg.add_argument('--group',type=int,default=32);arg.add_argument('--probe',type=int,default=512);arg.add_argument('--reps',type=int,default=4);arg.add_argument('--nq',type=int,default=4096);arg.add_argument('--profile',action='store_true');arg.add_argument('--tensor',action='store_true');arg.add_argument('--half',action='store_true');arg.add_argument('--fold',action='store_true');arg.add_argument('--compact-pack',action='store_true');arg.add_argument('--host-plan',action='store_true');arg.add_argument('--stream-codes',action='store_true');arg.add_argument('--cfg',type=int,default=1);a=arg.parse_args();a.half=a.half or a.fold;DD=256 if a.fold else 224;assert a.group<=256
cp.get_default_memory_pool().set_limit(size=1984*1024**2)
fn=Path(f'/home/kec23008/hbf-existing-baselines-2026-11-19/index_b{a.bits}.bin')
f=fn.open('rb');n,dim,nc,ex=struct.unpack('<QQQQ',f.read(32));flag=f.read(1);scale=np.frombuffer(f.read(8),'<f4');assert (n,dim,nc,ex)==(10000000,201,4096,a.bits-1)
sizes=np.frombuffer(f.read(nc*8),'<i8').copy();offsets=np.r_[0,np.cumsum(sizes)].astype(np.int64);assert offsets[-1]==n
tag=f.read(1);assert tag==b'\0',tag
rot=np.frombuffer(f.read(224*224*4),'<f4').copy().reshape(224,224);cent=np.frombuffer(f.read(4096*224*4),'<f4').copy().reshape(4096,224)
def mm(dtype,shape):
 pos=f.tell();count=int(np.prod(shape));f.seek(count*np.dtype(dtype).itemsize,1);return np.memmap(fn,mode='r',dtype=dtype,offset=pos,shape=shape)
hshort=mm('<u4',(n,7));hshortf=mm('<f4',(n,3));hlong=mm('u1',(n,224*ex//8));hfactor=mm('<f4',(n,2));hids=mm('<u4',(n,));trailer=f.read(4);assert trailer in [b'',b'RPR1'],(f.tell(),fn.stat().st_size,trailer);assert int(hids.max())==n-1
print('PARSED',n,dim,ex,'trailer',trailer,'pid',os.getpid(),flush=True)
short=None if a.stream_codes else cp.asarray(hshort);long=None if a.stream_codes else cp.asarray(hlong);factor=cp.asarray(hfactor);ids=cp.asarray(hids);S=cp.asarray(sizes);O=cp.asarray(offsets[:-1]);R=cp.asarray(rot);centers=cp.asarray(cent);cnorm=cp.sum(centers*centers,axis=1)
d=np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');queries=d['queries'][:a.nq];gt=d['gt'][:a.nq];raw=np.array(np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',mode='r',dtype='<f4',offset=8,shape=(n,200)),copy=True)
class Args(C.Structure):
 _fields_=[(x,C.c_void_p) for x in ['x','q','scores','vals','out','sizes','off','ids','tasks','pd','qp','sp','count','pairs','ms','ns']]+[('B',C.c_int),('factors',C.c_void_p),('cd',C.c_void_p),('base',C.c_longlong),('probes',C.c_int),('gs',C.c_int),('ng',C.c_int)]
def ptr(x):return None if x is None else x.data.ptr
def check(x):
 if x:raise RuntimeError('CUDA status '+str(x))
gemm=C.CDLL(str(P/('libdecoded_fold.so' if a.fold else ('libdecoded_half.so' if a.half else ('libdecoded_tensor.so' if a.tensor else 'libdecoded_gemm.so')))));gemm.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(Args),C.c_void_p];gemm.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_int,C.c_void_p]
sel=C.CDLL(str(P/'libdecoded_select.so'));sel.local_select.argtypes=[C.c_int,C.POINTER(Args),C.c_void_p]
api=C.CDLL(str(P/'libselection_api.so'));api.make_handle.argtypes=[C.c_void_p];api.make_handle.restype=C.c_void_p;api.api_select.argtypes=[C.c_void_p]*4+[C.c_longlong,C.c_int,C.c_int,C.c_int];api.scratch_peak.restype=C.c_ulonglong;handle=api.make_handle(cp.cuda.get_current_stream().ptr)
mod=cp.RawModule(code=(P/'decode_kernels.cu').read_text());decode=mod.get_function('decode_half' if a.half else 'decode');group=mod.get_function('group');hist=mod.get_function('hist');dot=mod.get_function('dot');fold_decode=mod.get_function('decode_fold');compact_pack=mod.get_function('compact_pack');clusters=cp.asarray(np.repeat(np.arange(4096,dtype=np.uint16),sizes)) if a.fold else None
def select(x,k):
 v=cp.empty((len(x),k),cp.float32);ix=cp.empty((len(x),k),cp.int32);check(api.api_select(handle,ptr(x),ptr(v),ptr(ix),len(x),x.shape[1],k,0));return v,ix
bounds=[(g,min(g+a.group,4096),int(offsets[g]),int(offsets[min(g+a.group,4096)])) for g in range(0,4096,a.group)]
if a.stream_codes:
 maxn=max(hi-lo for g,end,lo,hi in bounds);short=cp.empty((maxn,7),cp.uint32);long=cp.empty((maxn,224*ex//8),cp.uint8)
 ps=cp.cuda.alloc_pinned_memory(hshort.nbytes);pl=cp.cuda.alloc_pinned_memory(hlong.nbytes);pinshort=np.frombuffer(ps,np.uint32,count=hshort.size).reshape(hshort.shape);pinlong=np.frombuffer(pl,np.uint8,count=hlong.size).reshape(hlong.shape);pinshort[:]=hshort;pinlong[:]=hlong;short[:97].set(pinshort[:97]);long[:97].set(pinlong[:97])
stage=cp.empty((97,DD),cp.float16 if a.half else cp.float32)
# Independent scalar reconstruction check on real bit-packed codes.
lo=0;count=97
if a.fold:fold_decode((count,),(256,),(short,long,stage,np.int64(0),np.int32(count),np.int32(ex),factor,centers,cnorm,clusters,np.int64(0)))
else:decode(((count*224+255)//256,),(256,),(short,long,stage,np.int64(lo),np.int32(count),np.int32(ex)))
actual=stage[:count].get();expected=np.zeros_like(actual)
for v in range(count):
 l=int(np.searchsorted(offsets,v,side='right')-1)
 for j in range(224):
  bit=int(hshort[v,j//32])>>(31-j%32)&1;pos=j*ex;b=pos//8;shift=pos%8;x=int(hlong[v,b])<<8
  if shift+ex>8:x|=int(hlong[v,b+1])
  x=x>>(16-shift-ex)&((1<<ex)-1);code=np.float32((bit<<ex)+x-((1<<(ex+1))-1)*.5)
  expected[v,j]=np.float32(2*cent[l,j]-hfactor[v,1]*code) if a.fold else code
 if a.fold:expected[v,224]=-(hfactor[v,0]+cnorm.get()[l])
if a.fold:assert np.max(np.abs(expected.astype(np.float32)-actual.astype(np.float32)))<.002
else:assert np.array_equal(expected,actual)
(P/f'decode_check_b{a.bits}.json').write_text(json.dumps(dict(checked_vectors=count,dimensions=DD,exact_match=bool(np.array_equal(expected,actual)),index_file=str(fn),scalar_code_sha256=hashlib.sha256(expected.tobytes()).hexdigest()),indent=2))
del stage
def run(q,validate=False):
 B=len(q);marks=[];t=time.perf_counter_ns();gc.collect()
 def mark(name):e=cp.cuda.Event();e.record();marks.append((name,e))
 mark('start');dq=cp.asarray(q);qpadded=cp.zeros((B,224),cp.float32);qpadded[:,:200]=dq;qr=qpadded@R;cd=cp.sum(qr*qr,axis=1)[:,None]+cnorm[None,:]-2*(qr@centers.T);_,routes=select(-cd,a.probe);mark('rotation_route')
 counts=cp.zeros(4096,cp.int32);pairs=cp.empty(B*a.probe,cp.int32);hist(((B*a.probe+255)//256,),(256,),(routes,counts,np.int32(B),np.int32(a.probe)));po=cp.empty(4097,cp.int64);po[0]=0;cp.cumsum(counts.astype(cp.int64),out=po[1:]);counts.fill(0);group(((B*a.probe+255)//256,),(256,),(routes,counts,pairs,np.int32(B),np.int32(a.probe),po));allcounts=counts.copy();retv=cp.full((B,32),-cp.inf,cp.float32);reti=cp.full((B,32),-1,cp.int64);peak=0;copy_ms=0.;external_code_bytes=0;traffic=dict(decode_input_bytes=0,expanded_write_bytes=0,score_write_bytes=0,selected_pair_count=0);mark('group')
 hc=allcounts.get();maxwork=max(((hi-lo+512)*DD+int(hc[g:end].sum())*DD)//(2 if a.half else 1)+int((hc[g:end]*sizes[g:end]).sum()) for g,end,lo,hi in bounds);cp.get_default_memory_pool().free_all_blocks();workspace=cp.empty(maxwork,cp.float32);vals=cp.empty((B,(a.group+1)*32),cp.float32);out=cp.empty(vals.shape,cp.int64)
 if a.host_plan:
  plans=[];cplans=[]
  for gs0,end0,lo0,hi0 in bounds:
   cc=np.zeros(4096,np.int32);cc[gs0:end0]=hc[gs0:end0];bm=32 if a.cfg==0 else 64
   plans.append(np.stack([np.r_[0,np.cumsum(cc,dtype=np.int64)],np.r_[0,np.cumsum(cc.astype(np.int64)*sizes)],np.r_[0,np.cumsum(((cc+bm-1)//bm).astype(np.int64)*((sizes+127)//128))],np.r_[0,np.cumsum((cc+3)//4,dtype=np.int64)]]));cplans.append(cc)
  hp=np.asarray(plans);dp=cp.asarray(hp);dc=cp.asarray(cplans);fixed_ns=S.astype(cp.int32)
 for gi,(gs,end,lo,hi) in enumerate(bounds):
  ng=end-gs;off=O-lo
  if a.host_plan:counts=dc[gi];ms=counts;ns=fixed_ns;qp=dp[gi,0];sp=dp[gi,1];rows=int(hp[gi,0,-1]);sc=int(hp[gi,1,-1])
  else:
   counts=allcounts.copy();counts[:gs]=0;counts[end:]=0;ms=counts;ns=S.astype(cp.int32)
   qp=cp.empty(4097,cp.int64);qp[0]=0;cp.cumsum(ms,out=qp[1:]);sp=cp.empty_like(qp);sp[0]=0;cp.cumsum(ms.astype(cp.int64)*ns,out=sp[1:]);rows=int(qp[-1].get());sc=int(sp[-1].get())
  if rows==0:continue
  dsize=(hi-lo+512)*DD//(2 if a.half else 1);qsize=rows*DD//(2 if a.half else 1);dt=cp.float16 if a.half else cp.float32;stage=workspace[:dsize].view(dt).reshape(-1,DD);qg=workspace[dsize:dsize+qsize].view(dt).reshape(rows,DD);scores=workspace[dsize+qsize:dsize+qsize+sc];vals.fill(-cp.inf);out.fill(-1);vals[:,:32]=retv;out[:,:32]=reti
  if a.compact_pack:
   assert a.fold
   compact_pack((ng,),(256,),(qr,qg,counts,pairs,po,qp,np.int32(a.probe),np.int32(gs)))
  else:
   check(gemm.pack_launch(ptr(qr),ptr(qg),ptr(counts),ptr(pairs),ptr(po),ptr(qp),B,a.probe,cp.cuda.get_current_stream().ptr))
  if a.host_plan:tasks=dp[gi,2];stasks=dp[gi,3];nt=int(hp[gi,2,-1]);snt=int(hp[gi,3,-1])
  else:
   bm=32 if a.cfg==0 else 64;tasks=cp.empty(4097,cp.int64);tasks[0]=0;cp.cumsum(((ms+bm-1)//bm).astype(cp.int64)*((ns+127)//128),out=tasks[1:]);nt=int(tasks[-1].get());stasks=cp.empty_like(tasks);stasks[0]=0;cp.cumsum((counts+3)//4,out=stasks[1:]);snt=int(stasks[-1].get())
  mark('prepare')
  if a.stream_codes:
   cb=cp.cuda.Event();ce=cp.cuda.Event();cb.record();short[:hi-lo].set(pinshort[lo:hi]);long[:hi-lo].set(pinlong[lo:hi]);ce.record();ce.synchronize();copy_ms+=cp.cuda.get_elapsed_time(cb,ce);external_code_bytes+=(hi-lo)*224*a.bits//8;mark('code_h2d')
  if a.fold:fold_decode((hi-lo,),(256,),(short,long,stage,np.int64(0 if a.stream_codes else lo),np.int32(hi-lo),np.int32(ex),factor,centers,cnorm,clusters,np.int64(lo)))
  else:decode((((hi-lo)*224+255)//256,),(256,),(short,long,stage,np.int64(0 if a.stream_codes else lo),np.int32(hi-lo),np.int32(ex)))
  mark('decode')
  aa=Args(*[ptr(z) for z in [stage,qg,scores,vals,out,S,off,ids,tasks,po,qp,sp,counts,pairs,ms,ns]],B,ptr(factor),ptr(cd),lo,a.probe,gs,a.group)
  check(gemm.launch(a.cfg,0,nt,C.byref(aa),cp.cuda.get_current_stream().ptr));mark('gemm_affine')
  if validate and gs==0:
   hc=counts.get();l=int(np.flatnonzero(hc)[0]);qi=int(pairs[int(po[l].get())].get())//a.probe;nv=min(97,int(sizes[l]));v0=int(offsets[l]);codes=stage[v0-lo:v0-lo+nv].get().astype(np.float64);fq=qr[qi].get().astype(np.float16 if a.half else np.float32).astype(np.float64);cpu=-(np.array(hfactor[v0:v0+nv,0],np.float64)+float(cd[qi,l].get())+np.array(hfactor[v0:v0+nv,1],np.float64)*(codes[:,:224]@fq));cpu=codes@np.r_[fq,1.,np.zeros(31)] if a.fold else cpu;gpu=scores[int(sp[l].get()):int(sp[l].get())+nv].get();err=float(np.max(np.abs(cpu-gpu)));assert err<2e-5,err;print('SCORE_CHECK',err,flush=True)
  aa.tasks=ptr(stasks);check(sel.local_select(snt,C.byref(aa),cp.cuda.get_current_stream().ptr));mark('local_top32')
  retv,ri=select(vals,32);reti=cp.take_along_axis(out,ri,axis=1);mark('merge32');peak=max(peak,cp.get_default_memory_pool().used_bytes());traffic['decode_input_bytes']+=(hi-lo)*224*a.bits//8;traffic['expanded_write_bytes']+=(hi-lo)*DD*(2 if a.half else 4);traffic['score_write_bytes']+=sc*4;traffic['selected_pair_count']+=rows
  del qg,scores,stage,ri,aa
 del workspace,vals,out
 ids32=cp.asnumpy(reti);mid=time.perf_counter_ns();assert ids32.min()>=0 and ids32.max()<n;mark('candidate_d2h');gather_start=time.perf_counter_ns();hx=np.ascontiguousarray(raw[ids32]);gather_end=time.perf_counter_ns();mark('host_gather');dx=cp.asarray(hx);mark('rerank_h2d');ds=cp.empty((B,32),cp.float32);dot((8,B),(128,),(dx,dq,ds,np.int32(32)));_,ri=select(ds,10);ans=np.take_along_axis(ids32,cp.asnumpy(ri),axis=1);mark('rerank_compute_output');cp.cuda.runtime.deviceSynchronize();wall=(time.perf_counter_ns()-t)/1e6
 times={}
 for i in range(1,len(marks)):times[marks[i][0]]=times.get(marks[i][0],0.)+cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1])
 flat=np.unique(ids32);pages=np.unique(np.r_[flat*800//4096,(flat*800+799)//4096]);peak=max(peak,cp.get_default_memory_pool().used_bytes());assert peak+api.scratch_peak()<2*1024**3
 return ans,dict(wall_ms=wall,code_h2d_ms=copy_ms,external_code_bytes=external_code_bytes,producer_noncopy_ms=(mid-t)/1e6-copy_ms,producer_ms=(mid-t)/1e6,stages_ms=times,host_gather_ms=(gather_end-gather_start)/1e6,peak_live=peak,api_scratch_peak=api.scratch_peak(),device_used=cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0],raw_payload_bytes=ids32.nbytes//8*800,raw_cold_page_bytes=int(len(pages)*4096),logical_traffic=traffic)
if __name__=='__main__':
 stem=f'b{a.bits}_B{a.batch}_g{a.group}_p{a.probe}_cfg{a.cfg}'+('_fold' if a.fold else ('_half' if a.half else ('_tensor' if a.tensor else '_simt')))+('_stream' if a.stream_codes else '_resident')+('_plan' if a.host_plan else '')+('_compact' if a.compact_pack else '')+('_profile' if a.profile else '');rows=[]
 for rep in range(a.reps):
  gc.collect();cp.get_default_memory_pool().free_all_blocks();print('MEM_START',cp.get_default_memory_pool().used_bytes(),cp.get_default_memory_pool().total_bytes(),flush=True)
  outs=[]
  for lo in range(0,len(queries),a.batch):
   if a.profile and rep==1:cp.cuda.runtime.profilerStart()
   ans,r=run(queries[lo:lo+a.batch],validate=rep==0 and lo==0)
   if a.profile and rep==1:cp.cuda.runtime.profilerStop()
   outs.append(ans);r.update(rep=rep,offset=lo,batch=a.batch,bits=a.bits,group=a.group,cfg=a.cfg,probe=a.probe,tensor=a.tensor,half=a.half,fold=a.fold,compact_pack=a.compact_pack,host_plan=a.host_plan,stream_codes=a.stream_codes);rows.append(r)
  aa=np.concatenate(outs);rr=np.array([len(set(x)&set(y))/10 for x,y in zip(aa,gt)]);np.save(P/(stem+'_answers.npy'),aa);(P/(stem+'_results.json')).write_text(json.dumps(dict(rows=rows,recall=float(rr.mean()),good_fraction=float(np.mean(rr>=.9))),indent=2));print(stem,rep,'ms',np.mean([r['wall_ms'] for r in rows if r['rep']==rep]),'producer',np.mean([r['producer_ms'] for r in rows if r['rep']==rep]),'recall',rr.mean(),'good',np.mean(rr>=.9),flush=True)
 print('COMPLETE',flush=True)
