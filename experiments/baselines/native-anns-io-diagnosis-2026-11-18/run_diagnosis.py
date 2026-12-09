"""Real end-to-end matched I/O diagnosis. Remote only, one resident GPU index."""
import argparse,copy,queue,resource,shutil,time,os
from pathlib import Path
from types import SimpleNamespace
from native_service import Engine,NativeIO,ROOT,write,sha,np
ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--phase',choices=['smoke','regsmoke','screen','screen32','regscreen','quality','load','perturb'],required=True)
ap.add_argument('--backend',type=int,default=2);ap.add_argument('--inflight',type=int,default=16);ap.add_argument('--active',type=int,default=4);ap.add_argument('--cache-mb',type=int,default=0);ap.add_argument('--gap',type=int,default=8);ap.add_argument('--extent',type=int,default=64)
ap.add_argument('--count',type=int,default=1024);ap.add_argument('--duration',type=float,default=120);ap.add_argument('--rates',default='20,35');ap.add_argument('--seed',type=int,default=20261121);ap.add_argument('--reverse',action='store_true');ap.add_argument('--demands',action='store_true')
ap.add_argument('--profile',action=argparse.BooleanOptionalAction,default=True)
args=ap.parse_args()
base=dict(active=args.active,workers=32,backend=args.backend,inflight=args.inflight,cache_mb=args.cache_mb,gap=args.gap,extent=args.extent)
if args.phase=='smoke':cases=[dict(name=f'b{b}',config=dict(base,backend=b),start=0,count=8,verify=8,trace=True) for b in (0,1,2)]
elif args.phase=='regsmoke':cases=[dict(name=f'b{b}',config=dict(base,backend=b),start=0,count=8,verify=8,trace=True) for b in (3,4)]
elif args.phase=='screen':
 configs=[dict(base,backend=b,inflight=16,cache_mb=c,active=4,gap=8,extent=64) for c in (0,256,1024) for b in (0,1,2)]
 configs += [dict(base,backend=2,inflight=32,cache_mb=c,active=4,gap=8,extent=64) for c in (0,256,1024)]
 configs += [dict(base,backend=2,inflight=32,cache_mb=0,active=4,gap=2,extent=64),dict(base,backend=2,inflight=32,cache_mb=0,active=4,gap=32,extent=256),dict(base,backend=2,inflight=32,cache_mb=0,active=8,gap=8,extent=64)]
 cases=[dict(name=f'b{x["backend"]}_d{x["inflight"]}_c{x["cache_mb"]}_a{x["active"]}_g{x["gap"]}_r{rep}',config=x,start=0,count=64) for rep in range(2) for x in (configs if rep==0 else configs[::-1])]
elif args.phase in ('screen32','regscreen'):
 configs=[dict(base,backend=b,inflight=32,cache_mb=c,active=4,gap=8,extent=64) for c in (0,256,1024) for b in ((0,1,2) if args.phase=='screen32' else (2,3,4))]
 cases=[dict(name=f'b{x["backend"]}_d32_c{x["cache_mb"]}_r{rep}',config=x,start=0,count=64) for rep in range(2) for x in (configs if rep==0 else configs[::-1])]
elif args.phase=='quality':cases=[dict(name='quality',config=base,start=2000,count=args.count)]
elif args.phase=='perturb':cases=[dict(name=f'b{b}_p{int(p)}_r{i}',config=dict(base,backend=b),start=0,count=64,profile=p) for b in (0,args.backend) for i,p in enumerate((False,True,True,False))]
else:
 rates=list(map(float,args.rates.split(',')));rates=rates[::-1] if args.reverse else rates
 cases=[dict(name=f'rate{rate:g}_seed{args.seed}',config=base,start=2000,count=args.count,rate=rate,seed=args.seed) for rate in rates]
a=SimpleNamespace(tag=args.tag+'_init',bits=8,k=20000,active=8,workers=32,backend=0,inflight=16,cache_mb=0,gap=8,extent=64,start=0,count=8,rate=0,duration=args.duration,seed=args.seed,verify=0,trace=False,trace_queries=8,demands=args.demands,profile=args.profile)
engine=Engine(a);results=[]
shutil.copy2(__file__,engine.out/'source'/__file__.split('/')[-1])
write(ROOT/(args.tag+'_plan.json'),dict(args=vars(args),cases=cases,driver_sha256=sha(__file__),resource_cap=dict(gpu='same complete 8B index and persistent scratch',host_slots=8,worker_budget=32,inflight_cap=32,cache_cap_MiB=1024),scope='Same end-to-end workload and exact results; matched depth16 tests separate from depth32 capacity tuning. Not an exhaustive ANN algorithm comparison.'))
try:
 def thread_snapshot():
  result={};hz=os.sysconf('SC_CLK_TCK')
  for p in Path('/proc/self/task').iterdir():
   try:
    raw=(p/'stat').read_text();end=raw.rfind(')');v=raw[end+2:].split();result[p.name]=dict(name=raw[raw.find('(')+1:end],user_s=int(v[11])/hz,system_s=int(v[12])/hz)
   except FileNotFoundError:pass
  return result
 for case in cases:
  engine.io.close()
  for k,v in case['config'].items():setattr(a,k,v)
  a.tag=args.tag+'_'+case['name'];a.start=case['start'];a.count=case['count'];a.verify=case.get('verify',0);a.trace=case.get('trace',False);a.rate=case.get('rate',0);a.seed=case.get('seed',args.seed);a.profile=case.get('profile',args.profile)
  engine.out=ROOT/a.tag;engine.out.mkdir(exist_ok=False);engine.io=NativeIO(a.workers,a.cache_mb,a.backend,a.inflight)
  def reset():
   engine.free=queue.Queue()
   for i in range(a.active):engine.free.put(i)
   engine.rows=[];engine.io_events=[];engine.io_details=[];engine.demands=[];engine.profile_queries=0;engine.completed=0;engine.ref_checked=0
  reset();engine.run_closed([1793,111]);write(engine.out/'warmup.json',dict(rows=engine.rows,scope='two real warmup queries; not a thermal steady-state guarantee'))
  reset();manifest=copy.deepcopy(engine.manifest);manifest['args']=vars(a).copy();manifest['allocation_active_slots']=8;manifest['driver_sha256']=sha(__file__);manifest['run_phase']=args.phase;manifest['cache_cap_bytes']=a.cache_mb*1024**2;manifest['io_worker_buffer_cap_bytes']=a.inflight*256*4096
  manifest['io_resources']=engine.io.resources
  manifest['demand_capture']=dict(enabled=a.demands,max_requests=1024 if a.demands else a.trace_queries if a.trace else 0,max_payload_bytes=(1024 if a.demands else a.trace_queries if a.trace else 0)*(a.k*8*4+2*a.k*8+317*8),scope='separate bounded diagnostic metadata, no raw records duplicated; actual nbytes reported in result')
  write(engine.out/'manifest.json',manifest)
  qids=np.arange(a.start,a.start+a.count);t0=thread_snapshot();u0=resource.getrusage(resource.RUSAGE_SELF);m0=time.monotonic_ns();w0=time.time_ns()
  window=engine.run_open(qids,a.rate,a.duration,a.seed) if a.rate else engine.run_closed(qids)
  u1=resource.getrusage(resource.RUSAGE_SELF);window['measurement_anchor']=dict(monotonic_ns=m0,wall_ns=w0);window['process_cpu']=dict(user_s=u1.ru_utime-u0.ru_utime,system_s=u1.ru_stime-u0.ru_stime,voluntary_context_switches=u1.ru_nvcsw-u0.ru_nvcsw,involuntary_context_switches=u1.ru_nivcsw-u0.ru_nivcsw,scope='process CPU over full cohort/drain before serialization; not kernel-wide CPU')
  t1=thread_snapshot();window['thread_cpu']={tid:dict(name=v['name'],user_s=v['user_s']-t0[tid]['user_s'],system_s=v['system_s']-t0[tid]['system_s']) for tid,v in t1.items() if tid in t0};window['thread_cpu_scope']='Linux task utime/stime deltas; 1/CLK_TCK resolution. Native workers named ioS/ioD/ioU. Does not cover other kernel tasks/softirq.'
  result=engine.finish(window,close=False);results.append(dict(tag=a.tag,config=vars(a).copy(),**{k:v for k,v in result.items() if k not in ('rows','window')}))
  write(ROOT/(args.tag+'_summary.json'),dict(complete=False,results=results));print('CASE COMPLETE',a.tag,flush=True)
 engine.close();write(ROOT/(args.tag+'_summary.json'),dict(complete=True,results=results));print('SUITE COMPLETE',len(results),flush=True)
except BaseException as ex:
 engine.abort(ex);write(ROOT/(args.tag+'_failed.json'),dict(complete=False,error=repr(ex),results=results));raise
