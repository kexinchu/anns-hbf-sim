"""Expansion-dependent, full-page HBF transfer replay and shared bank placement."""
from collections import Counter, defaultdict, deque
from itertools import combinations
import heapq
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
TRACE = json.loads((OUT/"hns_trace.json").read_text())
T_R, TAU = 12., 4096/24000.
BANKS, CHANNELS, CAP = 256, 16, 32
N = len(json.loads((OUT/"hns_layout.json").read_text()))

def place(pairing):
    # A page's lifetime in one query runs from first through last touched expansion.
    # Avoid co-placing overlapping lifetimes; bank colors also balance channel traffic.
    adjacent = defaultdict(set)
    waves_by_page = defaultdict(set)
    for qi,query in enumerate(TRACE):
        times = defaultdict(list)
        for wi,wave in enumerate(query):
            for p in {pairing[v] for v in wave}:
                times[p].append(wi)
                waves_by_page[p].add((qi,wi))
        active = []
        for p,ts in sorted(times.items(),key=lambda x:x[1][0]):
            active = [(v,end) for v,end in active if end >= ts[0]]
            for v,end in active:
                adjacent[p].add(v)
                adjacent[v].add(p)
            active.append((p,ts[-1]))
    counts = np.zeros(BANKS,dtype=int)
    channel_cost = defaultdict(lambda: np.zeros(CHANNELS,dtype=int))
    bank_by_page = {}
    all_pages=sorted(set(pairing))
    limits = np.array([len(all_pages)//BANKS+(b<len(all_pages)%BANKS) for b in range(BANKS)])
    for p in sorted(all_pages,key=lambda p:(-len(adjacent[p]),-len(waves_by_page[p]),p)):
        conflicts = np.bincount([bank_by_page[v] for v in adjacent[p] if v in bank_by_page],minlength=BANKS)
        loads = [channel_cost[w] for w in waves_by_page[p]]
        cw = sum((2*z+1 for z in loads), np.zeros(CHANNELS))
        score = conflicts*10**6 + np.tile(cw,BANKS//CHANNELS)*16 + counts/limits
        score[counts >= limits]=math.inf
        b=int(np.argmin(score))
        bank_by_page[p]=b
        counts[b]+=1
        for w in waves_by_page[p]:
            channel_cost[w][b%CHANNELS]+=1
    assert np.array_equal(counts,limits)
    return bank_by_page

def replay(vector_page, banks):
    results=[]
    for query in TRACE:
        cache=[deque() for _ in range(BANKS)]
        total=0.; senses=0; paid=0; transfer_count=0
        for wave in query:
            ordered=list(dict.fromkeys(vector_page[v] for v in wave))
            if not ordered:continue
            transfer_count+=len(ordered)
            by_bank=defaultdict(list)
            for p in ordered:by_bank[banks[p]].append(p)
            eq=[];ready=defaultdict(deque);channel_busy=set();sense_busy=set()
            pending=set();todo={};credit=Counter()
            def issue(b,now):
                nonlocal senses
                ch=b%CHANNELS
                if b in sense_busy or not todo[b] or credit[ch]>=CAP:return
                if len(cache[b])==2 and cache[b][0] in pending:return
                if len(cache[b])==2:cache[b].popleft()
                p=todo[b].popleft()
                cache[b].append(p);pending.add(p);sense_busy.add(b);senses+=1;credit[ch]+=1
                heapq.heappush(eq,(now+T_R,0,b,p))
            def transfer(ch,now):
                if ready[ch] and ch not in channel_busy:
                    b,p=ready[ch].popleft()
                    channel_busy.add(ch)
                    heapq.heappush(eq,(now+TAU,1,b,p))
            before=senses
            for b,pp in sorted(by_bank.items()):
                todo[b]=deque()
                for p in pp:
                    if p in cache[b]:
                        ready[b%CHANNELS].append((b,p));pending.add(p);credit[b%CHANNELS]+=1
                    else:todo[b].append(p)
            assert all(v<=CAP for v in credit.values())
            for b in sorted(by_bank):issue(b,0.)
            for ch in range(CHANNELS):transfer(ch,0.)
            end=0.
            while eq:
                now,kind,b,p=heapq.heappop(eq)
                ch=b%CHANNELS
                if kind==0:
                    sense_busy.remove(b);ready[ch].append((b,p))
                else:
                    channel_busy.remove(ch);pending.remove(p);credit[ch]-=1
                transfer(ch,now)
                for bb in sorted(by_bank):
                    if bb%CHANNELS==ch:issue(bb,now)
                end=now
            assert not pending and not any(todo.values())
            total+=end;paid+=senses>before
        results.append(dict(time_us=total,senses=senses,sense_waves=paid,page_outputs=transfer_count))
    return results

def from_pairs(pairs):
    used=set();pages=[None]*N
    for p,(a,b) in enumerate(pairs):
        assert a not in used and b not in used
        pages[a]=pages[b]=p;used.update((a,b))
    for i,v in enumerate(v for v in range(N) if v not in used):
        pages[v]=len(pairs)+i//2
    return pages

def fixed_optimistic_bound(vector_page, banks):
    # Give all previously seen pages permanent residency; relax all channel contention
    # except mandatory per-wave transfers (and the serial senses on each fixed bank).
    total=0.
    for q in TRACE:
        seen=set()
        for wave in q:
            demand={vector_page[v] for v in wave}
            by_bank=Counter(banks[p] for p in demand-seen)
            channel=Counter(banks[p]%CHANNELS for p in demand)
            bound=max(channel.values(),default=0)*TAU
            for k in range(1,max(by_bank.values(),default=0)+1):
                late=Counter()
                for b,n in by_bank.items():
                    late[b%CHANNELS]+=max(0,n-k+1)
                bound=max(bound,k*T_R+max(late.values())*TAU)
            total+=bound
            seen|=demand
    return total/len(TRACE)

def lower():
    waves=0; vectors=0; lower_us=0.
    for q in TRACE:
        free={0:0}
        seen=0
        for wave in q:
            n=len(wave)
            if not n:continue
            waves+=1;seen+=n;vectors+=n
            for slots,count in list(free.items()):
                if 2*(slots+n)<=seen:
                    free[slots+n]=max(free.get(slots+n,0),count+1)
        paid=sum(bool(w) for w in q)-max(free.values())
        lower_us+=paid*T_R + sum(bool(w) for w in q)*TAU
    return lower_us/len(TRACE)

def main():
    original=[v//2 for v in range(N)]
    candidates={"original":(original,{p:p%BANKS for p in original})}
    candidates["bank_only"]=(original,place(original))
    pages=json.loads((OUT/"hns_layout.json").read_text())
    candidates["sense_optimum"]=(pages,{p:p%BANKS for p in pages})
    candidates["sense_optimum_recolored"]=(pages,place(pages))
    for path in sorted(OUT.glob("hns_latency_pairs*.json")):
        pairs=json.loads(path.read_text())
        pp=from_pairs(pairs)
        candidates[path.stem]=(pp,place(pp))
    out=dict(prefix_lower_us=lower(), fixed_layout_lower_us=fixed_optimistic_bound(*candidates["original"]))
    for name,(pp,banks) in candidates.items():
        rows=replay(pp,banks)
        out[name]=dict(mean_us=np.mean([r["time_us"] for r in rows]),
                       total_senses=sum(r["senses"] for r in rows),
                       total_paid_waves=sum(r["sense_waves"] for r in rows),per_query=rows)
    (OUT/"time_hns.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:v["mean_us"] if isinstance(v,dict) else v for k,v in out.items()})
if __name__=="__main__":main()
