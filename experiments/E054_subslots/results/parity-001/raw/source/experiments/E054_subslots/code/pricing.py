"""Reserve every baseline tick and charge real GPU deltas only when positive."""
import re
from collections import defaultdict
from statistics import median
from common import *
def allocate(ticks,weights):
    den=sum(weights);prefix=prev=0;parts=[]
    for w in weights:
        prefix+=w
        upto=round(ticks*prefix/den)
        parts.append(upto-prev);prev=upto
    assert sum(parts)==ticks
    return parts
def setup(case,name):
    parse=re.fullmatch(r'k(\d+)(?:l(\d+))?(?:g(\d+))?(nom|high|zero)?',name)
    slots=int(parse[1]);lead=int(parse[2] or slots)
    assert slots in FIXED[1:] and 1<=lead<=slots
    gate=int(parse[3] or 0)
    cal=parse[4]!='nom'
    tax={'high':20,'zero':0}.get(parse[4],2)
    parents=[pinned(P/'results/small-001','fit320/fees.csv'),pinned(E/'results/gpu-001','cost.csv')]
    if cal:parents.append(pinned(E/'results/score-002','scores.csv'))
    plan=plans(slots)
    costs=defaultdict(int);ms=defaultdict(list)
    for a in rows(parents[1]):
        c,r,b,t=(int(a[k]) for k in ('slots','rep','batch','trial'))
        if t>=0:costs[c,r,b,t]+=sum(int(a[k]) for k in ('emit_ns','bell_ns','cq_ns'))
    if cal:
        for a in rows(parents[2]):
            c,r,b,j=(int(a[k]) for k in ('slots','rep','batch','group'))
            ms[c,r,b,j].append(float(a['cuda_ms']))
        assert all(len(v)==3 for v in ms.values())
    frozen=[{k:int(v) for k,v in a.items()} for a in rows(parents[0])]
    deltas=[];fees=[]
    for t in range(32):
        r,b=divmod(t,16)
        old=frozen[2*t:2*t+2]
        groups=[g for g in plan if g['batch']==b]
        n=len(groups)
        def split(k):
            acc=[0]*n;low=0
            for a in old:
                high=low+a['pages']
                weights=[max(0,min(g['within']+g['pages'],high)-max(g['within'],low)) for g in groups]
                assert sum(weights)==a['pages']
                acc=[x+y for x,y in zip(acc,allocate(a[k],weights))]
                low=high
            return acc
        F=split('free_ticks');B=split('busy_ticks');P0=split('pre_ticks');Q=split('publish_ticks')
        base=sum(F);oldms=newms=0
        if cal:
            oldms=sum(median(ms[2,r,b,j]) for j in range(2))
            times=[median(ms[slots,r,b,j]) for j in range(n)];newms=sum(times)
            F=allocate(round(base*max(1,newms/oldms)),times)
        delta=median(costs[slots,r,b,i]-costs[2,r,b,i] for i in range(6))
        measured=delta/1000*14.56128/67
        control=max(0,measured,tax*(n-2))
        extra=allocate(round(TICKS*control),[1]*n)
        gate_us=tax if gate and b and gate<n else 0
        if gate_us:extra[gate]+=gate_us*TICKS
        deltas.append(dict(rep=r,batch=b,groups=n,gate_us=gate_us,control_raw_ns=delta,control_est_us=measured,control_us=control,
                           orig_ms=oldms,new_ms=newms,score_extra_us=(sum(F)-base)/TICKS,
                           busy_extra_us=sum(max(0,f-q) for f,q in zip(F,B))/TICKS))
        for j,g in enumerate(groups):
            fees.append(dict(rep=r,batch=b,group=j,pages=g['pages'],front_ticks=old[0]['front_ticks'] if j==0 else 0,
                         pre_ticks=P0[j]+extra[j],free_ticks=F[j],busy_ticks=max(F[j],B[j]),
                         post_ticks=old[-1]['post_ticks'] if j==n-1 else 0,publish_ticks=Q[j]))
    save(case/'deltas.csv',deltas);save(case/'fees.csv',fees)
    return dict(name=name,slots=slots,lead=lead,gate=gate,calibrated=cal,extra_us=tax,inputs={str(p):sha(p) for p in parents})
