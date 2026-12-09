#!/usr/bin/env python3
"""One native PipeANN process, matched warmup, external resource monitor.

Run on cloudsys01 only after the coordinator authorizes measurement. All native
queries execute closed-loop; no frozen-demand simulation is used.
"""
import argparse,array,hashlib,json,os,statistics,struct,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path('/home/kec23008/bc-native-closedloop-20261123'))
p.add_argument('--index',type=Path,default=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/indices/sift1m_r64pq32'))
p.add_argument('--output',type=Path,required=True)
p.add_argument('--split',choices=['tune','test','profile'],default='tune')
p.add_argument('--kind',choices=['timing','instrumented'],default='timing')
p.add_argument('--threads',type=int,default=8)
p.add_argument('--cpus',default='32-39')
p.add_argument('--width',type=int,default=8)
p.add_argument('--L',type=int,required=True)
p.add_argument('--mem-L',type=int,default=10)
p.add_argument('--mode',type=int,choices=[0,2],default=2)
p.add_argument('--nbr-type',choices=['pq','rabitq','rabitq4','rabitq8'],default='pq')
p.add_argument('--budget-mib',type=int,default=256)
p.add_argument('--trace-limit',type=int,default=0)
p.add_argument('--sqpoll',choices=['affinity','off','upstream'],default='affinity')
p.add_argument('--cold',action='store_true',help='Skip workload warmup; does not promise cold device caches')
p.add_argument('--cache-rank',type=Path)
p.add_argument('--cache-pages',type=int,default=0)
p.add_argument('--early-promote',type=int,choices=[0,1,2],default=0)
p.add_argument('--fill-window',type=int,choices=[0,1],default=0)
p.add_argument('--timeout',type=int,default=1800)
a=p.parse_args()
assert a.threads>0 and 0<a.width<=128 and a.L>=10 and a.mem_L>=0
assert not a.output.exists()
assert a.kind=='instrumented' or a.trace_limit==0
exe=a.root/'host-ablation-v1/bin/pipe-host-v3'
assert a.mode==2
assert a.cache_pages==0 or a.cache_rank
q=a.root/'data'/(a.split+'.fbin');gt=a.root/'data'/(a.split+'.truth')
env=dict(os.environ)
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS='1',
 PIPEANN_SCRATCH_THREADS=str(a.threads),PIPEANN_OUTPUT=str(a.output/'native'),
 PIPEANN_TRACE_LIMIT=str(a.trace_limit))
env['BC_FILL_WINDOW']=str(a.fill_window)
env.update(BC_PIPE_CACHE_PAGES=str(a.cache_pages),BC_EARLY_PROMOTE=str(a.early_promote))
if a.cache_rank:env['BC_PIPE_CACHE_RANK']=str(a.cache_rank)
if not a.cold:env['BC_WARMUP_FILE']=str(a.root/'data/cachetrain.fbin')
else:env.pop('BC_WARMUP_FILE',None)
if a.sqpoll=='upstream':env.pop('BC_SQPOLL_POLICY',None)
else:env['BC_SQPOLL_POLICY']=a.sqpoll
lib=a.root/'runtimes/pipeann/lib'
if lib.is_dir():env['LD_LIBRARY_PATH']=str(lib)+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
cmd=['taskset','-c',a.cpus,str(exe),'float',str(a.index),str(a.threads),str(a.width),str(q),str(gt),'10','l2',a.nbr_type,str(a.mode),str(a.mem_L),str(a.L)]
monitor=[sys.executable,str(a.root/'monitor_native.py'),'--output',str(a.output),'--lock',str(a.root/'measurement.lock'),
 '--budget-mib',str(a.budget_mib),'--timeout',str(a.timeout),'--',*cmd]
rc=subprocess.run(monitor,env=env).returncode
configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
configuration.update(command=cmd,env={k:env.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PIPEANN_SCRATCH_THREADS','PIPEANN_TRACE_LIMIT','PIPEANN_OUTPUT','BC_WARMUP_FILE','BC_SQPOLL_POLICY','BC_PIPE_CACHE_PAGES','BC_PIPE_CACHE_RANK','BC_EARLY_PROMOTE','BC_FILL_WINDOW','LD_LIBRARY_PATH']},
 binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(a.output/'configuration.json').write_text(json.dumps(configuration,indent=2)+'\n')
if rc:raise SystemExit(rc)
rows=[json.loads(l) for l in (a.output/f'native.L{a.L}.jsonl').read_text().splitlines()]
meta=json.loads((a.output/f'native.L{a.L}.meta.json').read_text())
with gt.open('rb') as f:
 n,k=struct.unpack('<II',f.read(8));truth=array.array('I');truth.frombytes(f.read(4*n*k))
 if sys.byteorder!='little':truth.byteswap()
assert n==len(rows)==meta['queries']
assert [r['query_row'] for r in rows]==list(range(n))
recalls=[];latencies=[]
for i,r in enumerate(rows):
 assert len(r['ids'])==len(set(r['ids']))==10 and all(0<=x<1000000 for x in r['ids'])
 recalls.append(len(set(r['ids']) & set(truth[i*k:i*k+10]))/10)
 latencies.append(r['end_us']-r['begin_us'])
 if meta['core_counters_enabled']:
  assert r['request_count']==r['completed_observed']
  assert r['requested_bytes']==r['completed_bytes']
  assert r['max_inflight']<=a.width
latencies.sort()
qpos=.99*(n-1);qlow=int(qpos);qhigh=min(n-1,qlow+1)
q99=latencies[qlow]+(qpos-qlow)*(latencies[qhigh]-latencies[qlow])
summary=dict(queries=n,recall_at_10=statistics.mean(recalls),qps=n/meta['batch_search_seconds'],
 mean_wrapper_us=statistics.mean(latencies),p99_wrapper_us=q99,
 native_meta=meta,logical_requested_bytes_mean=statistics.mean(r['requested_bytes'] for r in rows) if meta['core_counters_enabled'] else None,
 request_count_mean=statistics.mean(r['request_count'] for r in rows) if meta['core_counters_enabled'] else None,
 native_hops_mean=statistics.mean(r['native_hops'] for r in rows),
 scope='Closed-loop native query batch; timing excludes index load and matched warmup. Wrapper latency includes search call, not open-loop arrival queue. Native pipe hops zero is not zero dependency rounds. Detailed trace is diagnostic only.')
summary.update(host_miss_bytes_mean=4096*statistics.mean(r['host_misses'] for r in rows),host_hits_mean=statistics.mean(r['host_hits'] for r in rows),cache_rank_sha256=hashlib.sha256(a.cache_rank.read_bytes()).hexdigest() if a.cache_rank else None)
assert all(r['host_misses']+r['host_hits']==r['request_count']==r['completed_observed'] for r in rows)
(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
