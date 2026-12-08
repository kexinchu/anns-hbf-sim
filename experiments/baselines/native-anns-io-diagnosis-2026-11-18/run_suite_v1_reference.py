"""Remote-only finite compatible baseline screen; one resident corpus load."""
import argparse,copy,json,queue,shutil,time
from pathlib import Path
from types import SimpleNamespace
from native_service import Engine,NativeIO,ROOT,write,sha,np

ap=argparse.ArgumentParser();ap.add_argument('--bits',type=int,default=6);ap.add_argument('--tag',required=True);ap.add_argument('--phase',choices=['correctness','screen','refine','quality','load','trace'],required=True)
ap.add_argument('--active',type=int,default=8);ap.add_argument('--workers',type=int,default=32);ap.add_argument('--gap',type=int,default=0);ap.add_argument('--extent',type=int,default=64);ap.add_argument('--cache-mb',type=int,default=0)
ap.add_argument('--rates',default='10,20,40');ap.add_argument('--duration',type=float,default=15);ap.add_argument('--seeds',default='20261119');ap.add_argument('--count',type=int,default=1024)
args=ap.parse_args();k=50000 if args.bits==6 else 20000
a=SimpleNamespace(tag=args.tag+'_init',bits=args.bits,k=k,active=8,workers=16,cache_mb=0,gap=0,extent=64,start=0,count=64,rate=0,duration=args.duration,seed=20261118,verify=0,trace=False,trace_queries=8)
engine=Engine(a);results=[]
shutil.copy2(__file__,engine.out/'source'/Path(__file__).name)
try:
 if args.phase=='screen':
  configs=[dict(active=x,workers=w,gap=g,cache_mb=c) for x,w,g,c in [(1,16,0,0),(4,4,0,0),(4,16,0,0),(8,16,0,0),(8,32,0,0),(4,16,2,0),(4,16,8,0),(8,32,2,0),(8,32,0,256)]]
  cases=[dict(name=f'a{x["active"]}_w{x["workers"]}_g{x["gap"]}_c{x["cache_mb"]}',config=x,start=0,count=64) for x in configs]
 elif args.phase=='refine':
  configs=[dict(active=x,workers=w,gap=g,extent=e,cache_mb=0) for x,w,g,e in [(4,16,8,64),(4,16,32,256),(4,16,128,256),(8,32,32,256)]]
  cases=[dict(name=f'a{x["active"]}_w{x["workers"]}_g{x["gap"]}_e{x["extent"]}_rep{rep}',config=x,start=0,count=64,reverse=bool(rep)) for rep in range(2) for x in (configs if rep==0 else list(reversed(configs)))]
 elif args.phase=='correctness':cases=[dict(name='serial',config=dict(active=1,workers=16,gap=0,cache_mb=0),start=0,count=8,verify=8,trace=True),dict(name='pipeline',config=dict(active=8,workers=16,gap=2,cache_mb=16),start=0,count=8,verify=8,trace=True)]
 elif args.phase=='quality':cases=[dict(name='quality',config=dict(active=args.active,workers=args.workers,gap=args.gap,extent=args.extent,cache_mb=args.cache_mb),start=2000,count=args.count)]
 elif args.phase=='trace':cases=[dict(name=f'trace{int(tr)}_pass{rep}',config=dict(active=args.active,workers=args.workers,gap=args.gap,extent=args.extent,cache_mb=args.cache_mb),start=0,count=64,trace=tr) for rep in range(2) for tr in ([False,True] if rep==0 else [True,False])]
 else:
  rates=list(map(float,args.rates.split(',')));seeds=list(map(int,args.seeds.split(',')))
  cases=[dict(name=f'load{rate:g}_seed{seed}',config=dict(active=args.active,workers=args.workers,gap=args.gap,extent=args.extent,cache_mb=args.cache_mb),start=2000,count=args.count,rate=rate,seed=seed) for si,seed in enumerate(seeds) for rate in (rates if si%2==0 else list(reversed(rates)))]
 write(ROOT/(args.tag+'_plan.json'),dict(args=vars(args),cases=cases,driver_sha256=sha(__file__),scope='finite predeclared runtime screen; no exhaustive algorithm optimality'))
 for case in cases:
  engine.io.close()
  for key,value in case['config'].items():setattr(a,key,value)
  a.tag=args.tag+'_'+case['name'];a.start=case['start'];a.count=case['count'];a.verify=case.get('verify',0);a.trace=case.get('trace',False);a.rate=case.get('rate',0);a.seed=case.get('seed',20261118)
  engine.out=ROOT/a.tag;engine.out.mkdir(exist_ok=False)
  engine.io=NativeIO(a.workers,a.cache_mb)
  engine.free=queue.Queue()
  for i in range(a.active):engine.free.put(i)
  engine.rows=[];engine.io_events=[];engine.demands=[];engine.completed=0;engine.ref_checked=0
  engine.run_closed([1793,111])
  warmup=dict(rows=engine.rows,scope='real serving warmup; excluded from timed cohort, retained cache state')
  write(engine.out/'warmup.json',warmup)
  engine.rows=[];engine.io_events=[];engine.demands=[];engine.completed=0;engine.ref_checked=0
  manifest=copy.deepcopy(engine.manifest);manifest['args']=vars(a).copy();manifest['allocation_active_slots']=len(engine.slots);manifest['driver_sha256']=sha(__file__);manifest['run_phase']=args.phase
  manifest['cache_cap_bytes']=a.cache_mb*1024**2;manifest['io_worker_buffer_cap_bytes']=a.workers*256*4096
  write(engine.out/'manifest.json',manifest)
  qids=np.arange(a.start,a.start+a.count)
  if case.get('reverse'):qids=qids[::-1]
  window=engine.run_open(qids,a.rate,a.duration,a.seed) if a.rate else engine.run_closed(qids)
  result=engine.finish(window,close=False)
  results.append(dict(tag=a.tag,config=vars(a).copy(),**{key:value for key,value in result.items() if key not in ('rows','window')}))
  write(ROOT/(args.tag+'_summary.json'),dict(complete=False,results=results))
  print('CASE COMPLETE',a.tag,flush=True)
 engine.close();write(ROOT/(args.tag+'_summary.json'),dict(complete=True,results=results));print('SUITE COMPLETE',len(results),flush=True)
except BaseException as ex:
 engine.abort(ex);write(ROOT/(args.tag+'_failed.json'),dict(complete=False,error=repr(ex),results=results));raise
