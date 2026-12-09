import sys
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-epilogue-topk-2026-11-23')
from bench_fusion import *
import bench_fusion as old
DEST=Path('/home/kec23008/hbf-threshold-fusion-2026-11-23')
class AF(C.Structure):
 _fields_=A._fields_+[(n,C.c_void_p) for n in ['thresholds','kept','overflow']]+[('capacity',C.c_int)]
lib=C.CDLL(str(DEST/'libfilter.so'));lib.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(AF),C.c_void_p];lib.count_all.argtypes=[C.c_int,C.POINTER(AF),C.c_void_p];lib.finish.argtypes=[C.c_void_p]*3+[C.c_int]+[C.c_void_p]*3
lib.set_carveout.argtypes=[C.c_int];lib.set_carveout(50)
lib.post_filter.argtypes=[C.c_int,C.POINTER(AF),C.c_void_p]
cl=base
source=Path('/home/kec23008/hbf-official-topk-2026-11-20/generated_run.py').read_text();source=source[:source.index(' tasksets=')]
source=source.replace('def run_cut(cfg,fuse,pad=False,refresh=False,bucket=None,selector=-1,direct_mode=-1,chunk=1024):','def prepare():\n cfg=1;fuse=True;pad=False;refresh=False;bucket=None;selector=-1;direct_mode=3;chunk=0')
source+=' return locals()\n';exec(source);DEST.joinpath('generated_prepare.py').write_text(source)
def args(z,scores,vals,out,sizes,ns,sp,tasks,extra=None):
 pp=[X,z['qg'],scores,vals,out,sizes,O,ID,tasks,z['pd'],z['qp'],sp,z['counts'],z['pairs'],z['ms'],ns]
 return A(*map(ptr,pp),2048) if extra is None else AF(*map(ptr,pp),2048,*[ptr(x) for x in extra[:3]],extra[3])
def merge_seed(z):
 func['merge']((2048,z['chunks']),(256,),(z['vals'],z['out'],z['qo'],z['cv'],z['ci'],z['chunks'],1024))
 func['merge']((2048,1),(256,),(z['cv'],z['ci'],z['mo'],z['fv'],z['fi'],1,z['chunks']*10))
 return cp.min(z['fv'],axis=1)
def seed_plan(z,n):
 sz=cp.minimum(S,n);ns=sz.astype(cp.int32);sp=cp.empty(4097,cp.int64);sp[0]=0;cp.cumsum(z['ms'].astype(cp.int64)*ns,out=sp[1:])
 tasks=cp.empty_like(sp);tasks[0]=0;cp.cumsum(((z['ms']+63)//64).astype(cp.int64)*((ns+127)//128),out=tasks[1:])
 nt=int(tasks[-1].get());scores=cp.empty(int(sp[-1].get()),cp.float32)
 return sz,ns,sp,tasks,nt,scores
def new_run(seed_n=128,capacity=8192,force_threshold=None,post=False):
 wall=time.perf_counter_ns();z=prepare();marks=z['marks'];st=cp.cuda.get_current_stream().ptr
 def mark(n):e=cp.cuda.Event();e.record();marks.append((n,e))
 sz,ns,sp,tasks,nt,seedscore=seed_plan(z,seed_n)
 compact=cp.empty((2048,capacity),cp.float32);ids=cp.empty((2048,capacity),cp.int64);kept=cp.zeros(2048,cp.int32);overflow=cp.zeros(1,cp.int32)
 fullscore=cp.empty(z['scorecount'],cp.float32) if post else None
 mark('group_seed_prepare')
 a=args(z,seedscore,z['vals'],z['out'],sz,ns,sp,tasks);check(base.launch(1,0,nt,C.byref(a),st));mark('seed_gemm')
 a.tasks=ptr(z['stasks']);check(official.direct_select(3,0,z['snt'],C.byref(a),st));tau=merge_seed(z);mark('seed_select_threshold')
 if force_threshold is not None:tau.fill(force_threshold)
 if post:
  ab=args(z,fullscore,None,None,S,z['ns'],z['sp'],z['tasks']);check(base.launch(1,0,z['nt'],C.byref(ab),st));mark('materialized_gemm')
  a=args(z,fullscore,compact,ids,S,z['ns'],z['sp'],z['tasks'],(tau,kept,overflow,capacity));check(lib.post_filter(z['qg'].shape[0],C.byref(a),st));mark('post_filter')
 else:
  a=args(z,None,compact,ids,S,z['ns'],z['sp'],z['tasks'],(tau,kept,overflow,capacity));check(lib.launch(1,1,z['nt'],C.byref(a),st));mark('filtered_gemm')
 of=int(overflow.get()[0]);mark('overflow_check')
 fallback_ms=0
 if of:
  ans,f=old.run('baseline');fallback_ms=f['wall_ms'];mark('exact_fallback')
 else:
  check(lib.finish(ptr(compact),ptr(ids),ptr(kept),capacity,ptr(z['fv']),ptr(z['fi']),st));mark('final_select');ans=cp.asnumpy(z['fi']);mark('result_transfer')
 cp.cuda.runtime.deviceSynchronize();elapsed=(time.perf_counter_ns()-wall)/1e6
 times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}
 hkept=kept.get();work=int(cp.sum(S[z['routes']]).get())*400
 return ans,dict(name='threshold',wall_ms=elapsed,stages_ms=times,seed_n=seed_n,capacity=capacity,overflow=bool(of),fallback_ms=fallback_ms,kept_total=int(hkept.sum()),kept_max=int(hkept.max()),kept_p99=float(np.quantile(hkept,.99)),kept_min=int(hkept.min()),retention=float(hkept.sum()/(work/400)),seed_score_bytes=seedscore.nbytes,compact_capacity_bytes=compact.nbytes+ids.nbytes,compact_written_bytes=int(hkept.sum())*12,useful_flops=work,seed_tile_flops=nt*64*128*400,main_tile_flops=z['nt']*64*128*400,gpu_live_bytes=cp.get_default_memory_pool().used_bytes())
def preflight():
 z=prepare();full=cp.empty(z['scorecount'],cp.float32);st=cp.cuda.get_current_stream().ptr;a=args(z,full,z['vals'],z['out'],S,z['ns'],z['sp'],z['tasks']);check(base.launch(1,0,z['nt'],C.byref(a),st));rows=[]
 compare=cp.RawKernel(r'''extern "C" __global__ void cmp(const float*full,const float*seed,const long long*qp,const long long*fsp,const long long*ssp,const int*fn,const int*sn,unsigned long long*errors){int t=blockIdx.x,lo=0,hi=4096;while(lo+1<hi){int m=(lo+hi)/2;if(qp[m]<=t)lo=m;else hi=m;}int l=lo,r=t-qp[l];for(int j=threadIdx.x;j<sn[l];j+=blockDim.x)if(__float_as_uint(full[fsp[l]+(long long)r*fn[l]+j])!=__float_as_uint(seed[ssp[l]+(long long)r*sn[l]+j]))atomicAdd(errors,1ULL);}''','cmp')
 for n in [32,64,128,256]:
  ssz,sns,ssp,sts,snt,sc=seed_plan(z,n);sa=args(z,sc,z['vals'],z['out'],ssz,sns,ssp,sts);check(base.launch(1,0,snt,C.byref(sa),st));errors=cp.zeros(1,cp.uint64)
  compare((int(z['qp'][-1].get()),),(128,),(full,sc,z['qp'],z['sp'],ssp,z['ns'],sns,errors));mismatches=int(errors.get()[0]);assert mismatches==0,mismatches
  sz=cp.minimum(S,n);a=args(z,full,z['vals'],z['out'],sz,z['ns'],z['sp'],z['stasks']);check(official.direct_select(3,0,z['snt'],C.byref(a),st));tau=merge_seed(z);kept=cp.zeros(2048,cp.int32);dummy=cp.zeros(1,cp.int32)
  a=args(z,full,None,None,S,z['ns'],z['sp'],z['tasks'],(tau,kept,dummy,0));check(lib.count_all(int(z['qp'][-1].get()),C.byref(a),st));h=kept.get();assert h.min()>=10
  r=dict(seed_n=n,seed_bitwise_mismatches=mismatches,kept_min=int(h.min()),kept_median=float(np.median(h)),kept_p99=float(np.quantile(h,.99)),kept_max=int(h.max()),kept_total=int(h.sum()),retention=float(h.sum()/z['scorecount']));rows.append(r);print('PREFLIGHT',r,flush=True)
 DEST.joinpath('preflight.json').write_text(json.dumps(rows,indent=2));return rows
def one(name,seed_n=128,capacity=8192):
 ans,r=new_run(seed_n,capacity,post=name=='postfilter') if name in ('threshold','postfilter') else old.run('baseline' if name=='baseline' else 'immediate')
 r.update(name=name,**old.validate(ans));assert r['gpu_live_bytes']<32*1024**3;return ans,r
if __name__=='__main__':
 pf=preflight();tune=[]
 # Fixed bounded capacity independent of observed per-query maxima; overflow has exact fallback.
 capacity=8192
 for n in [32,64,128,256]:
  for _ in range(2):one('threshold',n,capacity)
  for rep in range(3):
   ans,r=one('threshold',n,capacity);r.update(repeat=rep);tune.append(r)
  print('TUNE',n,[(r['wall_ms'],r['kept_max'],r['overflow']) for r in tune[-3:]],flush=True)
 DEST.joinpath('tuning.json').write_text(json.dumps(tune,indent=2))
 n=min([32,64,128,256],key=lambda n:np.mean([r['wall_ms'] for r in tune if r['seed_n']==n]));DEST.joinpath('chosen.json').write_text(json.dumps(dict(seed_n=n,capacity=capacity),indent=2))
 # Force overflow to check the exact fallback, including its cost; not in ordinary performance means.
 ans,r=new_run(n,1);r.update(**old.validate(ans));assert r['overflow'];DEST.joinpath('overflow_check.json').write_text(json.dumps(r,indent=2))
 rows=[]
 for name in ['baseline','old_fused','postfilter','threshold']:
  for _ in range(2):one(name,n,capacity)
 for rep in range(12):
  jobs=['baseline','old_fused','postfilter','threshold']
  for name in jobs if rep%2==0 else jobs[::-1]:
   ans,r=one(name,n,capacity);r.update(repeat=rep);rows.append(r);np.save(DEST/('answers_'+name+'.npy'),ans)
  DEST.joinpath('results.json').write_text(json.dumps(rows,indent=2));print('PAIRED',rep,[(r['name'],r['wall_ms']) for r in rows[-4:]],flush=True)
 print('COMPLETE',flush=True)
