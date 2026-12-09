"""Read-only independent sweep audit; never opens CUDA or modifies source captures."""
import sqlite3,json,collections,hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
capture=p/'native-profile.sqlite'
db=sqlite3.connect('file:'+str(capture)+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
strings=dict(db.execute('select id,value from StringIds'))
def measure(intervals):
    events=[]
    for a,b in intervals:
        if b>a:events.extend(((a,1),(b,-1)))
    depth=0;last=0;total=0
    for t,d in sorted(events):
        if depth:total+=t-last
        depth+=d;last=t
    assert depth==0
    return total
def clip(rows,ranges):
    return [(max(a,c),min(b,d)) for a,b in rows for c,d in ranges if min(b,d)>max(a,c)]
nv=[dict(r) for r in db.execute('select * from NVTX_EVENTS where end is not null')]
kr=[dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL')]
rt=[dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')]
assert len({r['globalTid'] for r in nv})==1
assert {r['globalTid'] for r in rt}=={r['globalTid'] for r in nv}
assert len({r['globalPid'] for r in kr})==1
assert {r['deviceId'] for r in kr}=={0}
compute=[(r['start'],r['end']) for r in nv if (r['text'] or strings.get(r['textId'],'')) in ['NATIVE_SEARCH','NATIVE_REFINE']]
allgpu=[]
for name in ['KERNEL','MEMCPY','MEMSET']:
    allgpu.extend((r[0],r[1]) for r in db.execute('select start,end from CUPTI_ACTIVITY_KIND_'+name))
kw=measure(clip([(r['start'],r['end']) for r in kr],compute));cw=measure(compute);gw=measure(clip(allgpu,compute))
byapi=collections.defaultdict(list)
for r in rt:byapi[strings[r['nameId']]].extend(clip([(r['start'],r['end'])],compute))
api=[dict(name=k,union_ns=measure(v),calls=len(v)) for k,v in byapi.items()];api.sort(key=lambda x:-x['union_ns'])
api_union=measure(clip([(r['start'],r['end']) for r in rt],compute))
missing_launch=[r['correlationId'] for r in kr if r['correlationId'] not in {x['correlationId'] for x in rt}]
assert not missing_launch
r=json.loads((p/'P3-quality4096/summary.json').read_text())[0]
rows=[json.loads(x) for x in (p/'P3-quality4096/timeline.jsonl').read_text().splitlines()]
read_ps=sum(x['read_completed_ps']-x['address_known_ps'] for x in rows)
event_ms=r['gpu_measured']['search_ms']+r['gpu_measured']['refine_ms']
ref=json.loads((p/'profile-analysis.json').read_text())
assert kw==ref['kernel_in_compute_ns'] and cw==ref['compute_ranges_union_ns']
assert cw-gw==ref['unoccupied_by_recorded_gpu_activity_in_compute_ns']
a=np.load(p/'P3-quality4096/rep0.candidates.npy')[:32];b=np.load(p/'profile-endpoint/rep0.candidates.npy')
x=np.load(p/'P3-quality4096/rep0.ids.npy')[:32];y=np.load(p/'profile-endpoint/rep0.ids.npy')
prof=json.loads((p/'profile-endpoint/summary.json').read_text())[0]
out=dict(independent_sweep_matches=True,capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),
    kernel_union_ns=kw,compute_NVTX_ns=cw,GPU_activity_union_ns=gw,
    unoccupied_by_recorded_GPU_activity_ns=cw-gw,runtime_API_union_ns=api_union,
    compute_outside_recorded_runtime_ns=cw-api_union,api_intervals=api,
    kernel_count=len(kr),kernel_streams=sorted({r['streamId'] for r in kr}),kernels_without_runtime_correlation=missing_launch,
    formal_queries=r['queries'],formal_recall=r['recall'],formal_GPU_event_envelope_ms=event_ms,
    formal_P3_read_completion_path_ms=read_ps/1e9,read_completion_path_fraction=read_ps/1e12/r['modeled_seconds'],
    zero_read_fixed_other_cost_speedup=r['modeled_seconds']/(event_ms/1000),
    formal_first32_event_ms=rows[0]['search_gpu_ms']+rows[0]['refine_gpu_ms'],
    profile_first32_event_ms=prof['gpu_measured']['search_ms']+prof['gpu_measured']['refine_ms'],
    candidate_elements_different=int(np.sum(a!=b)),candidate_sets_different_queries=sum(set(s)!=set(t) for s,t in zip(a,b)),
    final_answer_queries_different=int(np.any(x!=y,axis=1).sum()),
    scope='Resident CAGRA, 8GiB, B32 serial pilot; conditional model only. P3 read completion includes sense/Core/link/local write/queueing. Profiler gaps are not removable overhead or SM utilization; do not extrapolate to other budgets/organizations.')
(p/'PROFILE_REVIEW.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
