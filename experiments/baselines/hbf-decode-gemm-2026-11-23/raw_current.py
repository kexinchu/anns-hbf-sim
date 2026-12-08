import sys,json,ctypes as C,gc,time,os,argparse
ap=argparse.ArgumentParser();ap.add_argument("--batch",type=int,default=2048);ap.add_argument("--nq",type=int,default=4096);ap.add_argument("--reps",type=int,default=4);ap.add_argument("--profile",action="store_true");ap.add_argument("--tensor",action="store_true");ap.add_argument("--half",action="store_true");args=ap.parse_args();print("PID",os.getpid(),flush=True)
from pathlib import Path
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
import bench_direct as m
P=Path('/home/kec23008/hbf-decode-gemm-2026-11-23');stem='raw_'+('half' if args.half else ('tensor' if args.tensor else 'simt'))+'_B'+str(args.batch)+('_profile' if args.profile else '')
d=m.np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/queries4096.npz');queries=d['queries'];gt=d['gt']
m.cl=m.bind(str(P/'libraw_half.so') if args.half else ('/home/kec23008/hbf-cutlass-2026-11-19/libcutlass_tensor_topk.so' if args.tensor else '/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so'))
if not args.tensor and not args.half:m.cl.set_carveout.argtypes=[C.c_int];m.cl.set_carveout(50)
m.originalID=m.ID;m.originalO=m.O
m.X=None;sys.modules['experiment'].X=None;gc.collect();m.cp.get_default_memory_pool().free_all_blocks();m.cp.get_default_memory_pool().set_limit(size=1600*1024**2)
if args.half:
 hp=m.cp.cuda.alloc_pinned_memory(m.host.size*2);hh=m.np.frombuffer(hp,m.np.float16,count=m.host.size).reshape(m.host.shape)
 for lo in range(0,len(hh),131072):hh[lo:lo+131072]=m.host[lo:lo+131072]
 m.host=hh;m.pinned=hp;sys.modules['experiment'].host=hh;sys.modules['experiment'].pinned=hp;gc.collect()
m.bounds=[(int(m.offsets[g]),int(m.offsets[g+256]) if g+256<4096 else 10000000) for g in range(0,4096,256)]
m.stage=m.cp.empty((max(b-a for a,b in m.bounds)+512,200),m.cp.float16 if args.half else m.cp.float32)
s=m.s.replace('B=2048;','B=len(q);')
s=s.replace(' B=len(q);',' global X,ID,O\n B=len(q);')
if args.half:s=s.replace('qg=cp.empty((int(qp[-1].get()),200),cp.float32)','qg=cp.empty((int(qp[-1].get()),200),cp.float16)')
a=s.index(' ms=cp.where');b=s.index(" func['merge']")
body=s[a:b]
body=body.replace(' ms=cp.where',' counts=allcounts.copy();counts[:group_start]=0;counts[group_start+256:]=0\n ms=cp.where',1)
body=body.replace(' vals=cp.empty(total*10,cp.float32);out=cp.empty(total*10,cp.int64);',' if group_start==0: vals=cp.full(total*10,-cp.inf,cp.float32);out=cp.full(total*10,-1,cp.int64)\n ')
# Scope all subsequent arrays normally; vals/out retain prior groups. Entire list is processed once.
loop=" allcounts=counts;copy_ms=0.;read_bytes=0;peak_live=0;peak_device=0\n for group_start,(lo,hi) in zip(range(0,4096,256),bounds):\n  startcopy=cp.cuda.Event();endcopy=cp.cuda.Event();startcopy.record();stage[:hi-lo].set(host[lo:hi]);endcopy.record();endcopy.synchronize();copy_ms+=cp.cuda.get_elapsed_time(startcopy,endcopy);read_bytes+=(hi-lo)*800;mark('raw_h2d')\n  X=stage;ID=originalID[lo:hi];O=originalO-lo\n"
loop+='\n'.join(' '+line for line in body.rstrip().split('\n'))+'\n'
loop+='  peak_live=max(peak_live,cp.get_default_memory_pool().used_bytes());peak_device=max(peak_device,cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0])\n  del qg,scores\n'
if args.half:loop=loop.replace('(hi-lo)*800','(hi-lo)*400')
s=s[:a]+loop+s[b:]
s=s.replace('return ans,dict(', 'return ans,dict(copy_ms=copy_ms,read_bytes=read_bytes,compute_endpoint_ms=elapsed-copy_ms,peak_live=peak_live,peak_device=peak_device,')
s=s.replace('scores.nbytes','0').replace('qg.nbytes','0')
s=s.replace("times={marks[i][0]:cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1]) for i in range(1,len(marks))}","times={}\n for i in range(1,len(marks)):times[marks[i][0]]=times.get(marks[i][0],0.)+cp.cuda.get_elapsed_time(marks[i-1][1],marks[i][1])")
# Repeated mark names are diagnostic only; endpoint and copy event sums are authoritative.
exec(s,m.__dict__);P.joinpath(stem+'_generated.py').write_text(s)
rows=[]
for B in [args.batch]:
 for rep in range(args.reps):
  answers=[]
  for lo in range(0,args.nq,B):
   m.q=queries[lo:lo+B]
   if args.profile and rep==1:m.cp.cuda.runtime.profilerStart()
   ans,r=m.run_cut(1,False,direct_mode=3,chunk=0)
   if args.profile and rep==1:m.cp.cuda.runtime.profilerStop()
   assert m.np.all((ans>=0)&(ans<10000000))
   answers.append(ans);r.update(batch=B,rep=rep,offset=lo,half=args.half,tensor=args.tensor,recall=float(m.np.mean([len(set(x)&set(y))/10 for x,y in zip(ans,gt[lo:lo+B])])),pid=os.getpid());rows.append(r)
  aa=m.np.concatenate(answers);ref=m.np.load('/home/kec23008/hbf-cuvs-batch-2026-11-20/reference_answers.npy')[:args.nq]
  agree=float(m.np.mean([set(x)==set(y) for x,y in zip(aa,ref)]));assert (agree==1. or args.half),agree
  m.np.save(P/(stem+'_answers.npy'),aa)
  print(B,rep,'wall/copy/compute',*[float(m.np.mean([r[k] for r in rows if r['batch']==B and r['rep']==rep])) for k in ['wall_ms','copy_ms','compute_endpoint_ms']], 'agreement',agree,flush=True)
  P.joinpath(stem+'_results.json').write_text(json.dumps(rows,indent=2))
print('COMPLETE',flush=True)
