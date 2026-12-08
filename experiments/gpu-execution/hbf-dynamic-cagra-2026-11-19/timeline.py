import sqlite3,json,re,csv,collections
from pathlib import Path
import numpy as np
root=Path('/dev/shm/kec23008-hbf-nsys/reports')
def stats(a):
    a=np.asarray(a,dtype=float)
    return dict(n=len(a),p50_us=float(np.median(a)/1000),p99_us=float(np.percentile(a,99)/1000),mean_us=float(np.mean(a)/1000)) if len(a) else {}
def union(intervals):
    total=0;end=-1
    for a,b in sorted(intervals):
        total+=max(0,b-max(a,end));end=max(end,b)
    return total
out={}
for label in ['native','async_graph','batch_graph']:
    p=root/(label+'.sqlite')
    if not p.exists():continue
    c=sqlite3.connect(p);c.row_factory=sqlite3.Row;c.execute('pragma temp_store=MEMORY')
    names=dict(c.execute('select id,value from StringIds'))
    rt=[dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME order by start')]
    bycor={r['correlationId']:r for r in rt}
    nv=[dict(r) for r in c.execute('select start,end,text from NVTX_EVENTS where text is not null order by start')]
    outer=next(r for r in nv if r['text']=='profile_'+label)
    submits=[r for r in nv if r['text'].startswith('submit q=')]
    done={int(re.search(r'q=(\d+)',r['text'])[1]):r for r in nv if r['text'].startswith('complete q=')}
    substarts=np.array([r['start'] for r in submits])
    def submission(t):
        i=int(np.searchsorted(substarts,t,side='right'))-1
        assert i>=0 and t<=submits[i]['end'],(label,t,i)
        return int(re.search(r'q=(\d+)',submits[i]['text'])[1])
    records=collections.defaultdict(list);kernels=collections.defaultdict(list);allgpu=[]
    for r in c.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'):
        r=dict(r);r['kind']='kernel';r['name']=names[r['demangledName']]
        if not outer['start']<=r['start']<=outer['end']:continue
        q=submission(bycor[r['correlationId']]['start']);records[q].append(r);kernels[r['name']].append(r['end']-r['start']);allgpu.append((r['start'],r['end']))
    for r in c.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY'):
        r=dict(r);r['kind']='H2D' if r['copyKind']==1 else 'D2H';r['name']=r['kind']
        if not outer['start']<=r['start']<=outer['end']:continue
        q=submission(bycor[r['correlationId']]['start']);records[q].append(r);allgpu.append((r['start'],r['end']))
    rows=[];edges=collections.defaultdict(list);witness=[]
    for sub in submits:
        q=int(re.search(r'q=(\d+)',sub['text'])[1]);rr=sorted(records[q],key=lambda r:r['start']);assert len(rr)==6,(label,q,len(rr))
        assert rr[0]['kind']=='H2D' and rr[-1]['kind']=='D2H'
        row=dict(query=q,submit_ns=sub['start'],submit_end_ns=sub['end'],h2d_start_ns=rr[0]['start'],h2d_end_ns=rr[0]['end'],device_done_ns=rr[-1]['end'],result_visible_ns=done[q]['start'],gpu_span_ns=rr[-1]['end']-rr[0]['start'],gpu_busy_union_ns=union([(r['start'],r['end']) for r in rr]))
        row['submit_to_h2d_ns']=rr[0]['start']-sub['start'];row['completion_notification_ns']=done[q]['start']-rr[-1]['end']
        for i in range(5):
            a,b=rr[i:i+2];gap=max(0,b['start']-a['end']);key=f'{i}_{a["kind"]}_to_{b["kind"]}';edges[key].append(gap)
            if i==2: # search -> final top-k, the actual dependent kernel boundary
                launch=bycor[b['correlationId']]
                witness.append(dict(query=q,predecessor_done_ns=a['end'],successor_start_ns=b['start'],launch_start_ns=launch['start'],launch_end_ns=launch['end'],successor_preissued=launch['end']<=a['end'],gap_ns=gap))
        rows.append(row)
    for w in witness:
        a,b=w['predecessor_done_ns'],w['successor_start_ns']
        intervals=[(max(a,r['start']),min(b,r['end'])) for q,rr in records.items() if q!=w['query'] for r in rr if r['start']<b and r['end']>a]
        w['other_query_gpu_coverage_ns']=union(intervals) if b>a else 0
        w['global_idle_in_edge_ns']=max(0,b-a)-w['other_query_gpu_coverage_ns']
    with open('timeline_'+label+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    Path('dependency_'+label+'.json').write_text(json.dumps(witness,indent=2))
    out[label]=dict(outer_ms=(outer['end']-outer['start'])/1e6,queries=len(rows),gpu_busy_union_fraction=union(allgpu)/(outer['end']-outer['start']),kernels={k:stats(v) for k,v in kernels.items()},edges={k:stats(v) for k,v in edges.items()},submit_to_h2d=stats([r['submit_to_h2d_ns'] for r in rows]),notification=stats([r['completion_notification_ns'] for r in rows]),gpu_span=stats([r['gpu_span_ns'] for r in rows]),within_request_uncovered=stats([r['gpu_span_ns']-r['gpu_busy_union_ns'] for r in rows]),topk_preissued_fraction=float(np.mean([w['successor_preissued'] for w in witness])))
Path('timeline_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
