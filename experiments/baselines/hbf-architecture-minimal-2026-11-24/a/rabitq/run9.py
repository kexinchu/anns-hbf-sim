from pathlib import Path
import json,subprocess,time,hashlib,re,threading,atexit
import numpy as np
root=Path(__file__).resolve().parent;out=root/'ninebit';out.mkdir(exist_ok=True)
assert not (out/'index_b9.bin').exists()
(out/'inputs').symlink_to(root/'inputs',target_is_directory=True)
known_pids=set();pid_records=[];monitor_rows=[];monitor_stop=threading.Event()
def snap():
 g=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
 return dict(time_ns=time.time_ns(),gpus_csv=g,compute_apps_csv=apps)
pre=snap();target_uuid=[x.split(',')[1].strip() for x in pre['gpus_csv'].splitlines() if x.split(',')[0].strip()=='1'][0]
assert not any(x.split(',')[0].strip()==target_uuid for x in pre['compute_apps_csv'].splitlines() if x.strip()),'GPU1 not idle before run'
(out/'gpu-preflight.json').write_text(json.dumps(pre,indent=2))
def monitor():
 with (out/'gpu-monitor.jsonl').open('w') as f:
  while not monitor_stop.is_set():
   r=snap();r['expected_child_pids']=sorted(known_pids);r['unexpected_gpu1_pids']=[int(x.split(',')[1]) for x in r['compute_apps_csv'].splitlines() if x.strip() and x.split(',')[0].strip()==target_uuid and int(x.split(',')[1]) not in known_pids];monitor_rows.append(r);f.write(json.dumps(r)+'\n');f.flush();monitor_stop.wait(.25)
mt=threading.Thread(target=monitor,daemon=True);mt.start()
def finish_monitor():
 monitor_stop.set();mt.join(timeout=10);bad=[x for x in monitor_rows if x['unexpected_gpu1_pids']];(out/'gpu-monitor-summary.json').write_text(json.dumps(dict(samples=len(monitor_rows),nominal_interval_s=.25,target_uuid=target_uuid,external_same_gpu_observed=bool(bad),invalid_due_to_observed_interference=bool(bad),violations=bad,children=pid_records),indent=2))
atexit.register(finish_monitor)
plan=dict(bits=9,metric='explicit L2Expanded',grid=dict(modes=[2,3],nprobes=[1792,2048],B=128),fallback='LUT16 mode0/nprobe2048 only if none of four reaches tune.965',tune_queries='0:512',test_queries='512:4608',stop='No further baseline expansion after this bounded9bit control')
(out/'plan-before-build.json').write_text(json.dumps(plan,indent=2))
def call(args,name):
 t=time.perf_counter()
 with (out/(name+'.log')).open('w') as f:
  proc=subprocess.Popen([str(root/'rabitq_ninebit')]+args,cwd=out,stdout=f,stderr=subprocess.STDOUT);known_pids.add(proc.pid);rec=dict(pid=proc.pid,phase=name,start_ns=time.time_ns());pid_records.append(rec);rc=proc.wait();rec['end_ns']=time.time_ns();rec['returncode']=rc;(out/'child-pids.json').write_text(json.dumps(pid_records,indent=2))
 print(name,rc,time.perf_counter()-t,flush=True);return rc
assert call(['build','9'],'build9')==0
G=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy');rows=[]
def qual(mode,probe):
 rc=call(['validation','9',str(mode),str(probe),'128'],f'tune-m{mode}-p{probe}')
 row=dict(mode=mode,nprobe=probe,batch=128,returncode=rc)
 if rc==0:
  stem=out/'validation_b9'/f'm{mode}_p{probe}_B128';ids=np.fromfile(stem.with_suffix('.i64'),np.int64).reshape(512,10);assert np.all((ids>=0)&(ids<10004480));assert all(len(set(x))==10 for x in ids)
  row['recall']=float(np.mean([len(set(x)&set(g))/10 for x,g in zip(ids,G[:512,:10])]))
  times=np.genfromtxt(stem.with_suffix('.csv'),delimiter=',',names=True);row['wall_qps']=float(1024/(times['wall_us'].sum()/1e6))
 rows.append(row);(out/'tune-summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
for mode in [2,3]:
 for probe in [1792,2048]:qual(mode,probe)
good=[r for r in rows if r['returncode']==0 and r['recall']>=.965]
if not good:qual(0,2048);good=[r for r in rows if r['returncode']==0 and r['recall']>=.965]
if not good:
 (out/'status.json').write_text(json.dumps(dict(complete=True,qualified=False,reason='No bounded tune point met.965 predeclared safety margin; retain8bit positive point')));raise SystemExit(0)
best=max(good,key=lambda x:x['wall_qps']);frozen=dict(chosen=best,plan=plan,freeze_before_test=True,driver_sha256=hashlib.sha256((root/'rabitq_ninebit.cu').read_bytes()).hexdigest(),quality_scope='Saved final-pass IDs only; each timing repetition is not independently quality-verified')
(out/'frozen.json').write_text(json.dumps(frozen,indent=2));assert call(['test','9',str(best['mode']),str(best['nprobe']),'128'],'test9')==0
stem=out/'test_b9'/f'm{best["mode"]}_p{best["nprobe"]}_B128';ids=np.fromfile(stem.with_suffix('.i64'),np.int64).reshape(4096,10);assert np.all((ids>=0)&(ids<10004480));assert all(len(set(x))==10 for x in ids);per=np.array([len(set(x)&set(g))/10 for x,g in zip(ids,G[512:4608,:10])]);times=np.genfromtxt(stem.with_suffix('.csv'),delimiter=',',names=True);rng=np.random.default_rng(20261124);boot=per[rng.integers(0,4096,(2000,4096))].mean(1)
result=dict(complete=True,qualified=True,chosen=best,recall_at10=float(per.mean()),recall_ci95=np.quantile(boot,[.025,.975]).tolist(),results=[dict(repeat=int(r),wall_qps=float(4096/(times[times['repeat']==r]['wall_us'].sum()/1e6)),wall_seconds=float(times[times['repeat']==r]['wall_us'].sum()/1e6)) for r in np.unique(times['repeat'])],external_raw_reads=0,quality_scope=frozen['quality_scope'],memory_log=[s for s in (out/'test9.log').read_text().splitlines() if s.startswith('SEARCH_DONE')],cuda_libraries=sorted(set(s.split(',',1)[1] for s in (out/'test9.log').read_text().splitlines() if s.startswith('CUDA_MAP,'))))
(out/'test-summary.json').write_text(json.dumps(result,indent=2));np.save(out/'test-recall-perquery.npy',per);print(json.dumps(result),flush=True)
