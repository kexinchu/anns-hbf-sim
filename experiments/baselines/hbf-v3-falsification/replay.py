"""Closed, single-query causal replay. A raw-bank issue is irrevocable.
Upper-fidelity limit: all final 32 candidates ready at t=0. Cold unshared pages.
One shared credit pool, 256 serialized banks; omitted link/transfer optimistic.
"""
import csv,json,time,heapq
from pathlib import Path
from collections import defaultdict
import numpy as np
R=Path(__file__).resolve().parent
z=np.load(R/'feedback.npz')
def plan_dag(ids,lb,tau):
    # OR node per candidate: verified exclusion or exact raw score;
    # shared raw-fetch node ready to discard when no unresolved consumer.
    refs=defaultdict(set)
    for i,x in enumerate(ids):refs[int(x)//2].add(i)
    for i,x in enumerate(ids):
        if lb[i]>tau+1e-10: refs[int(x)//2].discard(i)
    return {p for p,live in refs.items() if not live}
def plan_cursor(ids,lb,tau):
    p,c=np.unique(ids//2,return_counts=True)
    order=np.argsort(lb)
    dead=order[np.searchsorted(lb[order],tau+1e-10,side='right'):]
    np.subtract.at(c,np.searchsorted(p,ids[dead]//2),1)
    return set(p[c==0].tolist())
def timing(fn,*args):
    t=time.perf_counter_ns()
    for _ in range(12):result=fn(*args)
    return result,(time.perf_counter_ns()-t)/12000
def simulate(jobs,credit,tr,release=0,initial=()):
    # Greedy dispatch to any free bank, preserving per-bank order.
    busy=dict(initial); active=[]; ends={};starts={};now=release
    jobs=list(jobs)
    while jobs:
        active=[t for t in active if t>now]
        avail=next((i for i,p in enumerate(jobs) if busy.get(p%256,0)<=now),None)
        if avail is None or len(active)>=credit:
            now=min(t for t in [*active,*[busy.get(p%256,0) for p in jobs]] if t>now);continue
        p=jobs.pop(avail); starts[p]=now; ends[p]=busy[p%256]=now+tr;active.append(now+tr)
    return starts,ends
out=[]
for qi,(ids,d,lb,t) in enumerate(zip(z['ids'],z['exact'],z['lb'],z['timing'])):
    anchors=list(dict.fromkeys(ids[:10]//2));raw=list(dict.fromkeys(ids//2))
    suffix=list(dict.fromkeys(1000000+ids[10:]//7));tail=[p for p in raw if p not in anchors]
    tau=max(d[:10])
    dm,cm=timing(plan_dag,ids[10:],lb,tau);dc,cc=timing(plan_cursor,ids[10:],lb,tau)
    assert dm==dc
    for credit in (4,16,64):
      tr=12.
      _,direct=simulate(raw,credit,tr)
      for costkind,offset in [('cuda_event',0),('host_roundtrip',1)]:
       direct_end=max(direct.values())+t[offset]
       for method,control in [('incremental_DAG',cm),('indexed',cc)]:
        st,ed=simulate(anchors+suffix,credit,tr)
        ea=max(ed[p] for p in anchors);ef=max(ed[p] for p in suffix)
        # Single GPU stream, exact anchor then suffix bounds; evidence delivered when both finish.
        cert=max(ea+t[2+offset],ef)+t[4+offset]+control
        for wait in (False,True):
         # No-wait: send raw at first free credit, even before evidence.
         # Simulate guaranteed jobs and raw jointly; until evidence this is causal.
         # For no-wait give issued anchors/suffix strict dispatch priority by phase.
         phase_end=max(ed.values())
         release=max(phase_end,cert) if wait else phase_end
         s0,e0=simulate(tail,credit,tr,release)
         early={p for p in tail if s0[p]<cert}
         missed=set(tail)&dm-early
         # Replay prefix then issue surviving pending pages exactly at feedback.
         if wait: assert not early
         committed=[p for p in tail if p in early]
         late=[p for p in tail if p not in early and p not in dm]
         # Active early requests consume credits until completion. Feed these as
         # initial time reservations to the dispatcher at cert.
         def late_end(pending):
            busy={p%256:e0[p] for p in committed if e0[p]>cert}
            act=list(busy.values());now=cert;end=max([phase_end,cert]+[e0[p] for p in committed])
            pending=list(pending)
            while pending:
                act=[x for x in act if x>now]
                i=next((i for i,p in enumerate(pending) if busy.get(p%256,0)<=now),None)
                if i is None or len(act)>=credit:
                    now=min(x for x in act if x>now);continue
                p=pending.pop(i);busy[p%256]=now+tr;act.append(now+tr);end=max(end,now+tr)
            return end
         finish=late_end(late)
         restore=late_end([p for p in tail if p not in early])
         individual=sum(late_end([p for p in tail if p in late or p==k])>finish+1e-8 for k in missed)
         out.append(dict(q=qi,credit=credit,cost=costkind,method=method,wait=int(wait),raw=len(raw),suffix=len(suffix),potential=len(set(tail)&dm),saved=len(missed),individual_critical=individual,barrier_saved_us=restore-finish,critical_delta_us=finish+t[6+offset]-direct_end,direct_us=direct_end,net_us=finish+t[6+offset],control_us=control,
          # additional exposed wait for *same surviving raw set* (no future knowledge for actual policy)
          wait_penalty_us=max(0,late_end(late)-max([cert]+list(simulate([p for p in tail if p not in dm],credit,tr,phase_end)[1].values()))) if wait else 0,
          deferred_ready_bank_us=sum(max(0,cert-phase_end) for b in set(p%256 for p in tail if p not in dm)) if wait else 0))
with (R/'events.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for credit in (4,16,64):
 for method in ('incremental_DAG','indexed'):
  for wait in (0,1):
   a=[r for r in out if r['credit']==credit and r['cost']=='cuda_event' and r['method']==method and r['wait']==wait]
   print(credit,method,wait,{k:round(np.mean([r[k] for r in a]),3) for k in ['potential','saved','individual_critical','suffix','barrier_saved_us','wait_penalty_us','deferred_ready_bank_us','control_us','net_us','direct_us']})
