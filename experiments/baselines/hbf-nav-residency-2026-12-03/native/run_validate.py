#!/usr/bin/env python3
"""Remote-only semantic gates and calibration CLI; shared run_case supports an explicit frozen-final interval."""
import argparse,csv,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
from pivot_ranking_gate import validate_pivot_ranking
import numpy as np
GiB=1<<30;MiB=1<<20;N=10004480
ROOT=Path('/home/kec23008/hbf-nav-residency-2026-12-03')
def dump(p,z):p.write_text(json.dumps(z,indent=2))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def smi(args):
 p=subprocess.run(['nvidia-smi',*args],text=True,capture_output=True,timeout=15)
 if p.returncode:raise RuntimeError('nvidia-smi failed: '+p.stderr[-1000:])
 return list(csv.reader(p.stdout.strip().splitlines())) if p.stdout.strip() else []
def device(index):
 rows=smi(['--query-gpu=index,uuid,name','--format=csv,noheader,nounits'])
 for r in rows:
  if int(r[0])==index:
   if 'RTX A6000' not in r[2]:raise RuntimeError('Requested GPU is not RTX A6000: '+str(r))
   return r[1].strip()
 raise RuntimeError('GPU index unavailable')
def contexts():
 rows=smi(['--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'])
 return [dict(uuid=r[0].strip(),pid=int(r[1]),name=r[2].strip(),memory_mib=r[3].strip()) for r in rows if len(r)>=4]
def frozen_extra_inputs(env):
 files=set()
 for key in ['BC_CACHE_IDS','BC_ADJ_CACHE_IDS']:
  if env.get(key):files.add(Path(env[key]))
 if env.get('BC_NAV_PREFIX'):
  p=Path(env['BC_NAV_PREFIX']);files.update(x for x in p.parent.glob(p.name+'*') if x.is_file())
 return {str(p.resolve()):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)}
def stop_own(p):
 if p.poll() is not None:return
 os.killpg(p.pid,signal.SIGTERM)
 try:p.wait(timeout=5)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
def run_case(a,name,envextra,L,R,offset,count,batch,ctx,budget,trace=False,events=False,reps=3,warmups=1,allowed_rows=(4096,4608)):
 if not (allowed_rows[0]<=offset and offset+count<=allowed_rows[1]):raise RuntimeError('Query interval outside explicit run contract')
 out=a.out/name
 if out.exists():raise RuntimeError('Refusing to overwrite '+str(out))
 out.mkdir(parents=True)
 uuid=device(a.gpu);before=contexts();foreign=[x for x in before if x['uuid']==uuid]
 if foreign:
  dump(out/'blocked.json',dict(reason='target_GPU_has_existing_CUDA_context',contexts=before));raise BlockingIOError('Target A6000 busy; no process launched')
 env={k:v for k,v in os.environ.items() if not k.startswith('BC_')}
 env.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',OMP_WAIT_POLICY='PASSIVE',BC_DEVICE_BUDGET_BYTES=str(budget),BC_PINNED_BUDGET=str(GiB),BC_CONTEXTS=str(ctx),BC_REPS=str(reps),BC_WARMUPS=str(warmups),BC_PREFAULT_HOST='1',BC_EXPANDED_CAP='8192',BC_GATE_SUMMARY=str(out/'gate.json'),BC_NAV_STATS=str(out/'nav.json'))
 env.update(envextra)
 if R:env['BC_RERANK_R']=str(R)
 if trace:env.update(BC_RECORD_EXPANDED='1',BC_EXPANDED_OUT=str(out/'expanded.bin'),BC_GATE_TRACE=str(out/'trace.csv'),BC_NAV_WAVE_TRACE=str(out/'waves.csv'),BC_PHASE_TRACE=str(out/'phases.csv'))
 if events:env.update(BC_GPU_EVENTS='1',BC_GPU_EVENT_STATS=str(out/'gpu_events.json'))
 cmd=[str(a.driver),str(a.index),str(a.pq),str(a.query),str(offset),str(count),str(L),str(batch),str(out/'run')]
 conf=dict(command=cmd,environment={k:v for k,v in env.items() if k.startswith('BC_') or k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_WAIT_POLICY']},driver_sha256=sha(a.driver),target_uuid=uuid,preflight_all_contexts=before,frozen_extra_inputs=frozen_extra_inputs(env),scope='real host-memory/PCIe endpoint; no HBF hardware')
 dump(out/'config.json',conf);start=time.monotonic();reason=None;p=None
 with (out/'stdout.log').open('w') as log,(out/'gpu_guard.jsonl').open('w') as guard:
  p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  failures=0
  try:
   while p.poll() is None:
    try:
     seen=contexts();failures=0;foreign=[x for x in seen if x['uuid']==uuid and x['pid']!=p.pid]
     guard.write(json.dumps(dict(time=time.time(),own_pid=p.pid,all_contexts=seen))+'\n');guard.flush()
     if foreign:reason='foreign_CUDA_context_appeared';stop_own(p);break
    except (RuntimeError,subprocess.TimeoutExpired) as e:
     failures+=1;guard.write(json.dumps(dict(time=time.time(),monitor_error=str(e)))+'\n');guard.flush()
     if failures>=3:reason='GPU_isolation_not_verifiable';stop_own(p);break
    if time.monotonic()-start>a.case_timeout:reason='own_case_timeout';stop_own(p);break
    time.sleep(.5)
  except BaseException:
   stop_own(p);raise
  code=p.wait()
 if sha(a.driver)!=conf['driver_sha256'] or frozen_extra_inputs(env)!=conf['frozen_extra_inputs']:reason='binary_or_cache_or_pivot_input_changed_during_case'
 result=dict(exit_code=code,invalid_reason=reason,elapsed_seconds=time.monotonic()-start)
 if code or reason:dump(out/'status.json',result);raise RuntimeError('Invalid case '+name+': '+str(result))
 gate=json.loads((out/'gate.json').read_text());peak=gate['algorithm_device_peak_bytes']
 if peak>budget:raise RuntimeError('Budget violation survived driver guard')
 if gate['pinned_peak_bytes']>GiB:raise RuntimeError('Pinned budget exceeded')
 if a.gt:
  g=np.load(a.gt);g=g['ids'] if isinstance(g,np.lib.npyio.NpzFile) else g
  begin=offset-a.gt_start;gt=g[begin:begin+count,:10]
  if begin<0 or len(gt)!=count:raise RuntimeError('GT slice does not cover calibration query interval')
 else:gt=None
 timings=list(csv.DictReader((out/'run.timing.csv').open()));r=[]
 for rep in range(reps):
  ids=np.fromfile(out/f'run.rep{rep}.ids',dtype='<i4').reshape(count,10)
  dist=np.fromfile(out/f'run.rep{rep}.dist',dtype='<f4').reshape(count,10)
  found=np.fromfile(out/f'run.rep{rep}.found',dtype='<i4')
  if len(found)!=count or np.any(found<10) or np.any(ids<0) or np.any(ids>=N) or not np.isfinite(dist).all():raise RuntimeError('Invalid returned payload')
  if any(len(set(row))!=10 for row in ids):raise RuntimeError('Duplicate answer IDs')
  t=[x for x in timings if int(x['rep'])==rep]
  if len(t)!=1:raise RuntimeError('Timing repetition missing or duplicated')
  z=dict(rep=rep,wall_ms=float(t[0]['wall_ms']),major_faults=int(t[0]['major_faults']))
  if gt is not None:z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ids,gt)]))
  r.append(z)
 result.update(complete=True,algorithm_device_peak_bytes=peak,pinned_peak_bytes=gate['pinned_peak_bytes'],records=r,median_wall_ms=float(np.median([x['wall_ms'] for x in r])))
 if gt is not None:result['mean_recall']=float(np.mean([x['recall'] for x in r]))
 dump(out/'status.json',result);return result

def read_expanded(path,rep=0):
 rows={}
 with path.open('rb') as f:
  while True:
   b=f.read(16)
   if not b:break
   if len(b)!=16:raise RuntimeError('truncated expanded header')
   r,c,q,n=np.frombuffer(b,dtype='<i4')
   if n<0 or n>8192:raise RuntimeError('invalid expanded length')
   b=f.read(int(n)*4)
   if len(b)!=int(n)*4:raise RuntimeError('truncated expanded payload')
   v=np.frombuffer(b,dtype='<i4').copy()
   if np.any(v<0) or np.any(v>=N):raise RuntimeError('invalid expanded node')
   if r==rep:
    if int(q) in rows:raise RuntimeError('duplicate query expanded record')
    rows[int(q)]=v
 return rows

def semantic_identity(a):
 def stat(p):
  p=Path(p);z=p.stat();return dict(path=str(p.resolve()),bytes=z.st_size,mtime_ns=z.st_mtime_ns)
 return dict(driver_sha256=sha(a.driver),index=stat(a.index),query=stat(a.query),pq_prefix=str(a.pq.resolve()),pq_files=[stat(p) for p in sorted(a.pq.parent.glob(a.pq.name+'*')) if p.is_file()])
def require_semantic(a,path):
 if path is None:raise RuntimeError('Calibration requires --semantic-report from a successful matching semantic run')
 z=json.loads(path.read_text())
 if z.get('passed') is not True or z.get('identity')!=semantic_identity(a):raise RuntimeError('Semantic report is missing, failed or from a different binary/input identity')
 if not z.get('mixed_hit_miss_covered'):raise RuntimeError('Semantic report lacks mixed adjacency hit/miss coverage')
 if not z.get('capped_partial_cache_passed'):raise RuntimeError('Semantic report lacks terminal-cap cache equivalence coverage')
 return str(path.resolve())

def semantic(a):
 cases=[('coupled',{}),('deferred',{'BC_DEFER_RAW':'1'}),('hot',{'BC_DEFER_RAW':'1','BC_ADJ_CACHE_IDS':str(a.hot),'BC_ADJ_CACHE_NODES':str(a.semantic_nodes)}),('critical',{'BC_DEFER_RAW':'1','BC_ADJ_CACHE_IDS':str(a.critical),'BC_ADJ_CACHE_NODES':str(a.semantic_nodes)}),('full',{'BC_DEFER_RAW':'1','BC_SPLIT_ADJ':'1'})]
 if a.hot.stat().st_size>=N*4:cases.append(('partial_all',{'BC_DEFER_RAW':'1','BC_ADJ_CACHE_IDS':str(a.hot),'BC_ADJ_CACHE_NODES':str(N)}))
 for name,e in cases:run_case(a,'semantic_'+name,e,768,0,4096,8,8,1,8*GiB,trace=True,reps=1,warmups=0)
 ref=a.out/'semantic_coupled';paths=read_expanded(ref/'expanded.bin');assert set(paths)==set(range(8));audit=[]
 for name,e in cases:
  d=a.out/('semantic_'+name);p=read_expanded(d/'expanded.bin');same_paths=set(p)==set(paths) and all(np.array_equal(paths[q],p[q]) for q in paths)
  payload=all((d/f'run.rep0.{ext}').read_bytes()==(ref/f'run.rep0.{ext}').read_bytes() for ext in ['ids','dist','found'])
  if not same_paths or not payload:raise RuntimeError('Semantic mismatch: '+name)
  nav=json.loads((d/'nav.json').read_text());audit.append(dict(name=name,expanded_identical=same_paths,output_bit_identical=payload,nav=nav))
 # Event diagnostic must not replace the uninstrumented endpoint measurements.
 ev='semantic_hot_events';run_case(a,ev,cases[2][1],768,0,4096,8,8,1,8*GiB,events=True,reps=1,warmups=0)
 event_same=all((a.out/ev/f'run.rep0.{ext}').read_bytes()==(ref/f'run.rep0.{ext}').read_bytes() for ext in ['ids','dist','found'])
 if not event_same:raise RuntimeError('GPU-events diagnostic changes answers')
 evrows=json.loads((a.out/ev/'gpu_events.json').read_text())['repetitions'];evrows=[z for z in evrows if z['rep']==0]
 if len(evrows)!=1:raise RuntimeError('GPU-event repetition missing')
 for stage in ['query_pq_and_entry_ms','navigation_ready_compute_ms','terminal_ready_compute_ms']:
  metric=evrows[0]['stages'].get(stage,{})
  if metric.get('intervals',0)<=0 or not np.isfinite(metric.get('sum_ms',np.nan)) or metric.get('sum_ms',0)<=0:raise RuntimeError('Missing or invalid data-ready event stage: '+stage)
 # A correctness-only fixture guarantees both branches even when trained tail IDs are rare.
 fixture=np.unique(np.concatenate([v[1::8] for v in paths.values()])).astype('<u4')
 if not len(fixture):raise RuntimeError('Insufficient semantic path to create a mixed-cache fixture')
 fixture_path=a.out/'semantic_only_mixed_fixture.u32';fixture.tofile(fixture_path)
 fixture_env={'BC_DEFER_RAW':'1','BC_ADJ_CACHE_IDS':str(fixture_path),'BC_ADJ_CACHE_NODES':str(len(fixture))}
 run_case(a,'semantic_mixed_fixture',fixture_env,768,0,4096,8,8,1,8*GiB,trace=True,reps=1,warmups=0)
 d=a.out/'semantic_mixed_fixture';fp=read_expanded(d/'expanded.bin')
 if set(fp)!=set(paths) or any(not np.array_equal(paths[q],fp[q]) for q in paths):raise RuntimeError('Mixed fixture changes expanded sequence')
 if any((d/f'run.rep0.{ext}').read_bytes()!=(ref/f'run.rep0.{ext}').read_bytes() for ext in ['ids','dist','found']):raise RuntimeError('Mixed fixture changes payload')
 fs=json.loads((d/'nav.json').read_text())['repetitions'];fs=[z for z in fs if z['rep']==0]
 mixed=len(fs)==1 and fs[0]['adjacency_hits']>0 and fs[0]['external_node_requests']>0
 if not mixed:raise RuntimeError('Mixed fixture did not cover both cache branches')
 # Explicitly exercise the top-R branch used by calibration, at fixed L/R.
 for name,e in [('capped_deferred',{'BC_DEFER_RAW':'1'}),('capped_mixed',fixture_env)]:
  run_case(a,'semantic_'+name,e,768,64,4096,8,8,1,8*GiB,trace=True,reps=1,warmups=0)
 ca=a.out/'semantic_capped_deferred';cb=a.out/'semantic_capped_mixed';pa=read_expanded(ca/'expanded.bin');pb=read_expanded(cb/'expanded.bin')
 capped=set(pa)==set(pb) and all(np.array_equal(pa[q],pb[q]) for q in pa) and all((ca/f'run.rep0.{ext}').read_bytes()==(cb/f'run.rep0.{ext}').read_bytes() for ext in ['ids','dist','found'])
 if not capped:raise RuntimeError('Terminal-cap partial-cache equivalence failed')
 dump(a.out/'semantic_audit.json',dict(passed=True,capped_partial_cache_passed=capped,identity=semantic_identity(a),trace_query_id_scope='local_to_driver_slice; source_row=4096+trace_query_id',cases=audit,event_output_identical=event_same,mixed_hit_miss_covered=mixed,mixed_fixture_scope='Correctness-only calibration-path fixture, forbidden as a performance/training ranking',missing='packed-raw cache control not run in this fixed-record-layout protocol'))

def allocation(a):
 if a.pivot:dump(a.out/'pivot_ranking_provenance.json',validate_pivot_ranking(a))
 budget=4*GiB;reserve=64*MiB;mapping=N*4
 common={'BC_DEFER_RAW':'1'}
 base=run_case(a,'probe_base',common,1536,128,4096,128,a.batch,a.contexts,budget,reps=1,warmups=0)
 extra=budget-base['algorithm_device_peak_bytes']-mapping-mapping-reserve
 K=a.adj_nodes if a.adj_nodes is not None else (int(extra*a.adj_fraction)//260 if a.adj_fraction is not None else 65536)
 if K<=0 or K*260>extra:raise RuntimeError('Chosen adjacency count does not fit conservative primary allocation')
 if a.hot.stat().st_size<K*4:raise RuntimeError('Hot ranking shorter than K')
 if a.critical.stat().st_size!=K*4:raise RuntimeError('Critical ranking must be trained for exactly K nodes; do not truncate another capacity-specific set')
 arms={'codes_page':dict(common),'hotadj_page':dict(common,BC_ADJ_CACHE_IDS=str(a.hot),BC_ADJ_CACHE_NODES=str(K)),'criticaladj_page':dict(common,BC_ADJ_CACHE_IDS=str(a.critical),BC_ADJ_CACHE_NODES=str(K))}
 if a.pivot:
  if not getattr(a,'pivot_page',None):raise RuntimeError('Pivot arm requires its own training-derived --pivot-page ranking')
  arms['pivot_page']=dict(common,BC_NAV_PREFIX=str(a.pivot))
 else:dump(a.out/'missing_pivot.json',dict(reason='No author pivot artifact supplied; incomplete requested organization comparison'))
 configs={}
 for name,e in arms.items():
  probe=base if name=='codes_page' else run_case(a,'probe_'+name,e,1536,128,4096,128,a.batch,a.contexts,budget,reps=1,warmups=0)
  pages=max(0,(budget-probe['algorithm_device_peak_bytes']-mapping-reserve)//4096)
  if name in ['hotadj_page','criticaladj_page']:
   manifest_path=a.critical.parent/'manifest.json'
   manifest=json.loads(manifest_path.read_text())
   if not manifest.get('complete') or not manifest.get('strictly_disjoint') or manifest.get('page_count')!=pages or manifest.get('adjacency_capacity')!=K:
    raise RuntimeError('Conditioned cache manifest does not match measured allocation; retrain before calibration')
   if manifest.get('context_size')!=a.batch:
    raise RuntimeError('Conditioned training wave size differs from execution')
   if not isinstance(manifest.get('training_entry_node'),int) or not manifest.get('source_step0_provenance'):
    raise RuntimeError('Conditioned manifest lacks normalized training starter provenance')
   for path in [a.hot,a.critical]:
    item=manifest['output_files'].get(path.name,{})
    if item.get('sha256')!=sha(path) or path.stat().st_size!=K*4:
     raise RuntimeError('Conditioned cache identity/capacity mismatch')
   page_ids=np.fromfile(a.page,dtype='<u4',count=pages)
   frozen_pages=np.fromfile(a.critical.parent/'page_prefix.u32',dtype='<u4')
   if not np.array_equal(page_ids,frozen_pages):raise RuntimeError('Record cache prefix differs from conditioned training')
   for path in [a.hot,a.critical]:
    adj_ids=np.fromfile(path,dtype='<u4')
    if len(np.unique(adj_ids))!=K or np.intersect1d(adj_ids,page_ids).size:
     raise RuntimeError('Adjacency cache duplicate or overlap with frozen record cache')
  page_ranking=a.pivot_page if name=='pivot_page' else a.page
  if page_ranking.stat().st_size<pages*4:raise RuntimeError('Record ranking shorter than measured allocation')
  cfg=dict(e,BC_CACHE_IDS=str(page_ranking),BC_CACHE_PAGES=str(pages)) if pages else dict(e)
  # Verify the declared allocation with real workspace and fail, never silently exceed budget.
  check=run_case(a,'allocation_'+name,cfg,1536,128,4096,128,a.batch,a.contexts,budget,reps=1,warmups=0)
  configs[name]=dict(environment=cfg,adjacency_nodes=K if 'adj' in name else 0,record_cache_pages=pages,critical_set_requires_exact_capacity=True,verified_peak=check['algorithm_device_peak_bytes'])
 dump(a.out/'allocations.json',dict(budget=budget,reserve=reserve,configs=configs,scope='fixed allocations frozen using calibration-only probes, static trained caches'))
 return configs

def calibration(a,configs):
 if not a.gt:raise RuntimeError('--gt is required for calibration')
 results=[];selected={}
 for name,c in configs.items():
  good=[]
  for L in [512,768,1024]:
   for R in [64,128]:
    z=run_case(a,f'cal_{name}_L{L}_R{R}',c['environment'],L,R,4096,512,a.batch,a.contexts,4*GiB,reps=a.repeats,warmups=1)
    row=dict(arm=name,L=L,R=R,**z);results.append(row)
    if all(rep['recall']>=.965 for rep in z['records']):good.append(row)
    dump(a.out/'calibration.json',results)
  selected[name]=min(good,key=lambda x:x['median_wall_ms']) if good else dict(qualified=False,reason='No predeclared configuration reaches calibration recall .965')
 dump(a.out/'selected.json',dict(selected=selected,recall_floor=.965,test_launched=False,limitations=['static page cache only; no dynamic LRU','author pivot is entry-only, not cache-first lookahead','lower-code full-resident/native CAGRA controls are separate tasks','4GiB main point plus 8GiB semantics is not a full capacity frontier']))

def main():
 if socket.gethostname().split('.')[0] not in ['cloudsys01','cloudsys02','kexin-server']:raise RuntimeError('All execution must be remote')
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,default=ROOT/'native/driver');p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,default=1);p.add_argument('--mode',choices=['semantic','calibration','all'],default='semantic')
 p.add_argument('--index',type=Path,default=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index'));p.add_argument('--pq',type=Path,default=Path('/home/kec23008/hbf-diskann-2026-11-23/laion256_pq'));p.add_argument('--query',type=Path,default=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'))
 p.add_argument('--hot',type=Path,required=True);p.add_argument('--critical',type=Path,required=True);p.add_argument('--page',type=Path,required=True);p.add_argument('--pivot',type=Path);p.add_argument('--gt',type=Path);p.add_argument('--gt-start',type=int,default=0);p.add_argument('--semantic-nodes',type=int,default=16384);p.add_argument('--semantic-report',type=Path);p.add_argument('--adj-nodes',type=int);p.add_argument('--adj-fraction',type=float);p.add_argument('--batch',type=int,default=32);p.add_argument('--contexts',type=int,default=4);p.add_argument('--repeats',type=int,default=3);p.add_argument('--case-timeout',type=float,default=1200)
 p.add_argument('--pivot-page',type=Path,help='Page ranking trained on the supplied pivot navigation paths')
 a=p.parse_args()
 if a.batch*a.contexts>128:raise RuntimeError('Ready query window exceeds 128')
 if a.adj_fraction is not None and not 0<a.adj_fraction<=1:raise RuntimeError('Invalid allocation fraction')
 if a.semantic_nodes<=0 or min(a.hot.stat().st_size,a.critical.stat().st_size)<a.semantic_nodes*4:raise RuntimeError('Semantic ranking shorter than requested node count')
 if a.out.exists():raise RuntimeError('Output directory must be fresh')
 a.out.mkdir(parents=True);dump(a.out/'protocol.json',dict(train=[0,4096],calibration=[4096,4608],test=[4608,8704],test_launched=False,host=socket.gethostname(),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},source_sha256=sha(__file__)))
 if a.mode in ['semantic','all']:semantic(a)
 if a.mode in ['calibration','all']:
  report=a.out/'semantic_audit.json' if a.mode=='all' else a.semantic_report
  verified=require_semantic(a,report);dump(a.out/'semantic_prerequisite.json',dict(verified_report=verified))
  calibration(a,allocation(a))
 print('COMPLETE: requested semantic/calibration mode only; no held-out test launched')
if __name__=='__main__':
 try:main()
 except BlockingIOError as e:print('BUSY: '+str(e),file=sys.stderr);sys.exit(75)
