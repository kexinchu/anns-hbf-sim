import pathlib,subprocess,os,json,struct,hashlib
import numpy as np
r=pathlib.Path('/home/kec23008/bc-native-closedloop-20261123');p=r/'pipeann';out=p/'cqe-guard-correctness';out.mkdir(exist_ok=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PIPEANN_SCRATCH_THREADS='1',BC_SQPOLL_POLICY='off',BC_WARMUP_FILE=str(p/'correctness/off_warmup.fbin'),PIPEANN_TRACE_LIMIT='0')
# Same 32 profile queries and native PQ32/nav10 parameters, independent of NVMe performance.
for kind,mode in [('timing',2),('instrumented',2),('timing',0)]:
 name=f'{kind}-mode{mode}';env['PIPEANN_OUTPUT']=str(out/name)
 exe=p/(kind+'-cqe-guard')/'build-static/tests/search_disk_index'
 cmd=['taskset','-c','16',str(exe),'float',str(p/'variants/pq-nav10/index'),'1','8',str(r/'data/profile.fbin'),str(r/'data/profile.truth'),'10','l2','pq',str(mode),'10','100']
 with (out/(name+'.log')).open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print(name,'finished',flush=True)
def fbin(path):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype='<f4',offset=8,mode='r',shape=(n,d))
x=fbin(r/'data/base.fbin');q=fbin(r/'data/profile.fbin')
with (r/'data/profile.truth').open('rb') as f:
 n,k=struct.unpack('<II',f.read(8));gt=np.fromfile(f,dtype='<u4',count=n*k).reshape(n,k)
report={};results={}
for path in sorted(out.glob('*.L100.jsonl')):
 rows=[json.loads(l) for l in path.read_text().splitlines()];assert len(rows)==32
 recalls=[]
 for i,row in enumerate(rows):
  assert row['query_row']==i and len(set(row['ids']))==10
  diff=x[row['ids']].astype('f8')-q[i].astype('f8');exact=np.sum(diff*diff,axis=1)
  assert np.array_equal(exact,np.asarray(row['distances'])),(path,i)
  recalls.append(len(set(row['ids'])&set(gt[i,:10].tolist()))/10)
  if path.name.startswith('instrumented'):
   assert row['requested_bytes']==row['completed_bytes'] and row['request_count']==row['completed_observed']
 report[path.name]={'queries':32,'recall_at_10':float(np.mean(recalls)),'max_fp64_error':0,'rows_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 results[path.name]=[row['ids'] for row in rows]
left=results['timing-mode2.L100.jsonl'];right=results['instrumented-mode2.L100.jsonl']
prior=[json.loads(l)['ids'] for l in (p/'cloudsys01-probes/pipe-deploy-pq-nav10-off/native.L100.jsonl').read_text().splitlines()]
outcome={'cases':report,'guard_timing_instrumented_ordered_top10_equal':sum(a==b for a,b in zip(left,right)),
 'prior_unguarded_01_profile_ordered_top10_equal':sum(a==b for a,b in zip(left,prior)),
 'comparison_limit':'Prior01 has8workers/full512warmup; guard02 has1worker/2warmup. Parity is correctness support, not matched performance or strict schedule identity.',
 'scope':'CPU/HDD correctness only. Each native read CQE now fail-fast checks actual result against matching request length. No01 files modified.'}
(out/'GUARD_CORRECTNESS.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome,indent=2))
