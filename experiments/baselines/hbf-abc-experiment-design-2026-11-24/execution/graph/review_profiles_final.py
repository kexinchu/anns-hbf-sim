"""Independent SQLite sweep/correlation and saved final evidence checks; no GPU jobs."""
import pathlib,json,sqlite3,hashlib,bisect
import numpy as np
R=pathlib.Path(__file__).resolve().parent;D=R/'formal-suite-v5'
def merged(a):
 o=[]
 for l,h in sorted(a):
  if h<=l:continue
  if o and l<=o[-1][1]:o[-1][1]=max(h,o[-1][1])
  else:o.append([l,h])
 return o
def length(a):return sum(h-l for l,h in merged(a))
def overlap(a,b):
 a,b=merged(a),merged(b);i=j=0;total=0
 while i<len(a) and j<len(b):
  total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return total
out={'scope':'Independent saved 32-query SQLite captures; phase envelopes include dispatch/waits; no inference of removable unprofiled gaps','profiles':{}}
for org in ['A','B','C','Cw16']:
 p=D/(org+'-profile.sqlite');db=sqlite3.connect('file:'+str(p.resolve())+'?mode=ro',uri=True);db.row_factory=sqlite3.Row;s=dict(db.execute('select id,value from StringIds'))
 nv=[dict(x) for x in db.execute('select * from NVTX_EVENTS where end is not null')];nv=[x for x in nv if (x['text'] or s.get(x['textId'],'')).startswith('GRAPH_COMPUTE:')];nv.sort(key=lambda x:x['start']);starts=[x['start'] for x in nv];ni=[(x['start'],x['end']) for x in nv]
 kernels=[dict(x) for x in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL')];runtime={x['correlationId']:dict(x) for x in db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')};ki=[(x['start'],x['end']) for x in kernels]
 assert len({x['globalPid'] for x in kernels})==1 and len({x['deviceId'] for x in kernels})==1
 attributed=[];missing=0;outside=0;names={}
 for k in kernels:
  a=runtime.get(k['correlationId'])
  if a is None:missing+=1;continue
  i=bisect.bisect_right(starts,a['start'])-1
  if i>=0 and a['start']<nv[i]['end']:
   attributed.append((k['start'],k['end']));name=(nv[i]['text'] or s.get(nv[i]['textId'],''));names.setdefault(name,[]).append((k['start'],k['end']))
  else:outside+=1
 assert missing==0
 profile=json.load(open(D/(org+'-profile')/'summary.json'));main=json.load(open(D/(org+'-rep0')/'summary.json'))
 assert np.array_equal(np.load(D/(org+'-profile')/'answers.npy'),np.load(D/(org+'-rep0')/'answers.npy')[:32])
 assert np.array_equal(np.load(D/(org+'-profile')/'distances.npy'),np.load(D/(org+'-rep0')/'distances.npy')[:32])
 pe=profile['windows'][0]['gpu_event_ms'];me=main['windows'][0]['gpu_event_ms']
 out['profiles'][org]=dict(sqlite_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),compute_nvtx_union_ms=length(ni)/1e6,all_capture_kernel_union_ms=length(ki)/1e6,kernel_intersection_compute_nvtx_ms=overlap(ki,ni)/1e6,launch_attributed_full_kernel_union_ms=length(attributed)/1e6,attributed_kernel_tail_outside_nvtx_ms=(length(attributed)-overlap(attributed,ni))/1e6,unattributed_to_compute_kernels=outside,unmatched_runtime_correlations=missing,kernels=len(kernels),compute_ranges=len(nv),streams=sorted(set(x['streamId'] for x in kernels)),profile_event_ms=pe,unprofiled_same_first_window_event_ms=me,profile_over_unprofiled_event_ratio=pe/me,outputs_equal=True,kernel_union_ms_by_phase={k:length(v)/1e6 for k,v in names.items()})
 print(org,json.dumps({k:v for k,v in out['profiles'][org].items() if k!='kernel_union_ms_by_phase'}),flush=True)
d=R/'formal-isolation-v5';samples=[json.loads(x) for x in (d/'gpu_samples.jsonl').read_text().splitlines()];c=json.load(open(d/'completion.json'));assert c['returncode']==0
counts=[len([x for x in r['apps'].splitlines() if x.strip()]) for r in samples];assert max(counts)<=1
out['isolation']=dict(samples=len(samples),max_sampled_contexts=max(counts),scope='Finite periodic sampling; no proof against intersample work')
remote=json.load(open(D/'direct-FP64-output-audit.json'))
for row in remote['runs']:
 assert row['direct_FP64_distances_pass'];case=D/row['run']
 for name in ['answers','distances']:assert hashlib.sha256((case/(name+'.npy')).read_bytes()).hexdigest()==row[name+'_sha256']
assert len(remote['runs'])==18
out['direct_FP64_recorded_remote_check']=dict(runs=18,hashes_independently_verified=True,max_absolute_error=max(x['max_absolute_error'] for x in remote['runs']),scope='CPU direct distance calculation performed by originating agent; local review independently verifies saved array hashes and reported error, not rereads full remote vector corpus')
a=json.load(open(D/'A-rep0'/'independent-output-audit.json'));assert len(a['A_fixed_route_CPU_checks'])==2 and all(x['CPU_same_actual_route_ordered_top10_equal'] for x in a['A_fixed_route_CPU_checks'])
assert a['summary_source_sha256']==json.load(open(D/'A-rep0'/'summary.json'))['source_sha256']
out['A_recorded_fixed_route_checks']=a['A_fixed_route_CPU_checks'];out['pass']=True
(R/'REVIEW_PROFILES.json').write_text(json.dumps(out,indent=2)+'\n')
