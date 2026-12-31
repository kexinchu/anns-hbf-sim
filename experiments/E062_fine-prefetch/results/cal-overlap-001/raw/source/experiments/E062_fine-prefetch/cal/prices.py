"""Pair new same-device timings to E054 K4/L3. Never reprice the control."""
import sys
from collections import defaultdict
from statistics import mean,median
from common import *

A=E.parent/'E054_subslots'
def apportion(total,weights):
    # Round cumulative allocations as in E054. Exact per-ancestor conservation.
    scale=sum(weights);out=[];prev=prefix=0
    for w in weights:
        prefix+=w
        upto=round(total*prefix/scale)
        out.append(upto-prev)
        prev=upto
    assert prev==total
    return out

def build(out,ctrl,sc):
    paths=[pinned(A/'results/lead-001','k4l3/fees.csv'),
           pinned(E/'results'/ctrl,'cost.csv'),pinned(E/'results'/sc,'scores.csv'),
           pinned(E/'results'/ctrl,'checks.json'),pinned(E/'results'/sc,'stats.json'),
           pinned(E/'results'/sc,'checks.csv'),pinned(A/'results/gpu-001','checks.json')]
    put(out/'inputs.json',{rel(p):sha(p) for p in paths})
    checks,stats=(json.loads(p.read_text()) for p in paths[3:5])
    payload=stats['peak_bytes']+checks['bytes_used']+40*2**20
    assert payload<7*2**30
    for r in range(2):
        signed=json.loads(paths[6].read_text())['sq']
        key=f'k4/commands{r}.bin'
        assert checks['sq'][str(BIG/ctrl/key)]==signed[str(ROOT/'build/e054-subslots/gpu-001'/key)]
        assert checks['sq'][str(BIG/ctrl/f'k64/commands{r}.bin')]==sha(BIG/ctrl/f'k64/commands{r}.bin')
        chk=rows(paths[5])
        for n in (4,64):
            assert sum(int(a['hits']) for a in chk if int(a['slots'])==n and int(a['rep'])==r)==9742
    control=defaultdict(int);gpu=defaultdict(list)
    for a in rows(paths[1]):
        k=tuple(int(a[c]) for c in ('slots','rep','batch','trial'))
        if k[-1]>=0: control[k]+=sum(int(a[c]) for c in ('emit_ns','bell_ns','cq_ns'))
    for a in rows(paths[2]):
        k=tuple(int(a[c]) for c in ('slots','rep','batch','group'))
        gpu[k].append(float(a['cuda_ms']))
    assert len(control)==2*32*6 and len(gpu)==2*(713+48) and all(len(v)==3 for v in gpu.values())
    old=[{k:int(v) for k,v in a.items()} for a in rows(paths[0])]
    tables={s:[] for s in ('fees','zero','nom')}
    summaries=[]
    for t in range(32):
        r,b=divmod(t,16)
        parents=old[3*t:3*t+3]
        assert all((x['rep'],x['batch'],x['group'])==(r,b,j) for j,x in enumerate(parents))
        slots=[]
        for p in parents:
            counts=[min(16384,p['pages']-v) for v in range(0,p['pages'],16384)]
            terms={k:apportion(p[k],counts) for k in ['pre_ticks','publish_ticks','free_ticks','busy_ticks']}
            for j,n in enumerate(counts):
                slots.append(dict(rep=r,batch=b,group=len(slots),pages=n,front_ticks=0,pre_ticks=terms['pre_ticks'][j],
                                  free_ticks=terms['free_ticks'][j],busy_ticks=terms['busy_ticks'][j],
                                  post_ticks=0,publish_ticks=terms['publish_ticks'][j]))
        slots[0]['front_ticks']=parents[0]['front_ticks']
        slots[-1]['post_ticks']=parents[-1]['post_ticks']
        n=len(slots)
        base=sum(a['free_ticks'] for a in parents)
        elapsed4=sum(median(gpu[4,r,b,j]) for j in range(3))
        dt=[median(gpu[64,r,b,j]) for j in range(n)]
        elapsed64=sum(dt)
        effective=max(1,elapsed64/elapsed4)
        free=apportion(round(base*effective),dt)
        inc_ns=median(control[64,r,b,i]-control[4,r,b,i] for i in range(6))
        estimated=max(0,inc_ns/1000*14.56128/67)
        price=max(estimated,2*(n-3))
        for tag,amount in [('nom',0),('zero',estimated),('fees',price)]:
            parts=apportion(round(amount*TICKS),[1]*n)
            for j,src in enumerate(slots):
                a=src.copy()
                if tag!='nom':
                    a['pre_ticks']+=parts[j]
                    a['free_ticks']=free[j]
                    a['busy_ticks']=max(a['busy_ticks'],free[j])
                tables[tag].append(a)
        summaries.append(dict(rep=r,batch=b,groups=n,k4_score_ms=elapsed4,k64_score_ms=elapsed64,ratio=elapsed64/elapsed4,
            extra_free_us=(sum(free)-base)/TICKS,raw_control_ns=inc_ns,control_est_us=estimated,control_us=price,
            extra_busy_us=sum(max(0,v-x['busy_ticks']) for v,x in zip(free,slots))/TICKS))
    for tag,table in tables.items():
        assert len(table)==1426 and sum(a['pages'] for a in table)==2*N
        save(out/(tag+'.csv'),table)
    save(out/'deltas.csv',summaries)
    stats={k:mean(v[k] for v in summaries) for k in summaries[0] if k not in ('rep','batch')}
    stats['charged_memory_bytes']=payload
    put(out/'summary.json',stats);print(stats)
if __name__=='__main__':build(Path(sys.argv[1]),*sys.argv[2:])
