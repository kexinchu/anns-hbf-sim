"""SOURCE ONLY event model for same-GPU release schedules; no driver or fitting.

Caller supplies measured-producer-derived release times and actual page sets.
All query requests share bank FIFO, channel FIFO, page credits and deduplication.
This remains the legacy full-response model, not a measured HBF endpoint.
"""
from collections import deque
import heapq,math

def simulate_releases(releases,banks=256,channels=16,slots=2,credits=32,
                      sense_us=2.72,bytes_per_us=24000.,retain_tags=True):
    """releases: [(raw_ready_us, query_id, ordered_unique_page_ids), ...].

    Pending/active identical pages share one transaction and response-ready time;
    after transaction completion there is no free GPU payload cache. Resident
    bank hits still transfer4096B. Requests do not pin a bank tag before admission.
    State is never replaced with a hand-authored per-bank delay.
    """
    assert banks%channels==0 and slots==2 and credits>0 and sense_us>=0 and bytes_per_us>0
    times=[x[0] for x in releases];ids=[x[1] for x in releases]
    assert all(math.isfinite(t) and t>=0 for t in times) and len(set(ids))==len(ids)
    todo=[deque() for _ in range(banks)];tags=[deque() for _ in range(banks)]
    protected=[set() for _ in range(banks)];sensing=[False]*banks
    inflight=[0]*channels;wire_busy=[False]*channels;ready=[deque() for _ in range(channels)]
    jobs={};remaining={};done={};events=[];serial=0;transactions=0;senses=0;hits=0;merged=0
    snapshots={};arrival={q:t for t,q,_ in releases}
    def push(t,kind,value):
        nonlocal serial
        serial+=1;heapq.heappush(events,(t,serial,kind,value))
    for t,q,pages in releases:
        pages=tuple(map(int,pages));assert len(set(pages))==len(pages) and all(p>=0 for p in pages)
        remaining[q]=len(pages);push(t,'release',(q,pages))
    def transfer(c,t):
        if not wire_busy[c] and ready[c]:
            p=ready[c].popleft();wire_busy[c]=True;push(t+4096/bytes_per_us,'transfer',p)
    def issue(b,t):
        nonlocal transactions,senses,hits
        c=b%channels
        if not todo[b] or inflight[c]>=credits or len(protected[b])>=slots:return False
        p=todo[b][0];hit=p in tags[b]
        if not hit:
            if sensing[b] or (len(tags[b])==slots and tags[b][0] in protected[b]):return False
            if len(tags[b])==slots:tags[b].popleft()
            tags[b].append(p);sensing[b]=True;senses+=1
        else:hits+=1
        todo[b].popleft();protected[b].add(p);inflight[c]+=1;transactions+=1
        jobs[p]['admitted']=True
        if hit:ready[c].append(p);transfer(c,t)
        else:push(t+sense_us,'sense',p)
        return True
    def admit(t):
        for b in range(banks):
            while issue(b,t):pass
    while events:
        t,_,kind,v=heapq.heappop(events)
        if kind=='release':
            q,pages=v
            snapshots[q]=dict(time_us=t,queued_unique_pages=sum(map(len,todo)),
                admitted_pages=sum(inflight),slot_tags=[list(x) for x in tags],
                protected_pages=[sorted(x) for x in protected],sensing_banks=list(sensing))
            for p in pages:
                if p in jobs:jobs[p]['consumers'].append(q);merged+=1
                else:jobs[p]=dict(consumers=[q],admitted=False);todo[p%banks].append(p)
            if not pages:done[q]=t
            admit(t)
        elif kind=='sense':
            p=v;b=p%banks;c=b%channels;sensing[b]=False
            ready[c].append(p);transfer(c,t)
            while issue(b,t):pass
        else:
            p=v;b=p%banks;c=b%channels
            assert p in protected[b] and jobs[p]['admitted']
            wire_busy[c]=False;protected[b].remove(p);inflight[c]-=1
            if not retain_tags:tags[b].remove(p)
            for q in jobs[p]['consumers']:
                remaining[q]-=1
                if remaining[q]==0:done[q]=t
            del jobs[p];transfer(c,t)
            for bb in range(c,banks,channels):
                while issue(bb,t):pass
    assert not jobs and all(x==0 for x in remaining.values()) and set(done)==set(ids)
    return dict(completion_us=done,response_stage_us={q:done[q]-arrival[q] for q in ids},
                snapshots=snapshots,senses=senses,bank_hits=hits,merged_consumers=merged,
                unique_transactions=transactions,final_tags=[list(x) for x in tags])
