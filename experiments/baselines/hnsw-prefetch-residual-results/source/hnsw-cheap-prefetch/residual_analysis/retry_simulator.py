"""Causal HBF event replay. Times are modeled IO waits, not measured E2E.

Full 4KB transfers, finite FIFO bank slots, bounded host LRU, nonpreemptive
sense/transfer, channel credits. Outstanding reads merge. All issued speculative
reads drain and are charged even after the last demand; result latency excludes
that trailing drain (reported separately). No distance-compute overlap assumed.
"""
from collections import OrderedDict, deque, Counter
from dataclasses import dataclass
import heapq
import numpy as np

@dataclass(frozen=True)
class Config:
    banks: int = 256
    channels: int = 16
    slots: int = 2
    credits: int = 32
    sense_us: float = 2.72
    page_bytes: int = 4096
    channel_bytes_per_us: float = 24000.
    host_cache_pages: int = 256
    skip_resident_prefetch: bool = False
    compute_us_per_wave: float = 0.
    compute_us_per_vector: float = 0.
    policy_overhead_us: float = 0.
    exact_intercept_us: float = 0.
    exact_per_vector_us: float = 0.
    exact_cost_by_count: dict | None = None



def distance_cost(count, config):
    if count <= 0:
        return 0.
    if config.exact_cost_by_count is None:
        return config.exact_intercept_us + config.exact_per_vector_us * count
    points = sorted((int(n), float(t)) for n, t in config.exact_cost_by_count.items())
    assert points and all(n >= 0 and t >= 0 for n, t in points)
    if count > points[-1][0]:
        raise ValueError(f"Exact-distance count {count} exceeds measured domain {points[-1][0]}")
    return float(np.interp(count, [n for n, t in points], [t for n, t in points]))

def replay_query(query, vector_page, page_bank=None, config=Config(), policy='none', budget=4, lookahead=1, candidate_k=1, frontier_weight=.1):
    c=config
    assert c.banks%c.channels==0 and c.slots>0 and c.credits>0 and c.host_cache_pages>=0
    waves=query['demands'] if isinstance(query,dict) else query
    predictions=query.get('predictions',[[] for _ in waves]) if isinstance(query,dict) else [[] for _ in waves]
    bank=lambda p: int(page_bank[p]) if page_bank is not None else p%c.banks
    pagewaves=[list(dict.fromkeys(int(vector_page[v]) for v in w)) for w in waves]
    buffers=[deque() for _ in range(c.banks)]
    origins={}; host=OrderedDict(); outstanding={}; events=[]; operations=[]
    sensing=set(); transferring=set(); credits=[0]*c.channels
    preparation_us=float(query.get('preparation_us',0.)) if isinstance(query,dict) else 0.
    now=preparation_us; sequence=0; ready_sequence=0; current_wave=-1; required=set(); ever=set()
    pending_candidates=deque();wave_admitted=0
    retry_enabled=bool(getattr(policy,'retry_enabled',False))
    st=Counter(time_us=0.,senses=0,page_outputs=0,output_bytes=0,bank_hits=0,host_hits=0,
               prefetch_issued=0,prefetch_senses=0,prefetch_outputs=0,prefetch_useful=0,
               merged_demand=0,bank_evictions=0,prefetch_bank_evictions=0,
               host_evictions=0,prefetch_host_evictions=0,prefetch_rejected=0,
               demand_wait_us=0.,waves=0,compulsory_pages=0,full_hit_waves=0)
    def useful(r):
        if r and r['prefetch'] and not r['used']:
            r['used']=True; st['prefetch_useful']+=1
    def enqueue(p,spec):
        nonlocal sequence
        if p in outstanding or p in host: return False
        r=dict(page=p,bank=bank(p),prefetch=spec,used=not spec,state='pending',seq=sequence,issue=now,issue_wave=current_wave,sense=False)
        sequence+=1; outstanding[p]=r; operations.append(r)
        if spec: st['prefetch_issued']+=1
        return True
    def refill(from_event=False):
        nonlocal wave_admitted
        if not retry_enabled:return
        while pending_candidates and wave_admitted<budget:
            p=pending_candidates[0];b=bank(p)
            if p in required or p in outstanding or p in host or (c.skip_resident_prefetch and p in buffers[b]):
                pending_candidates.popleft();continue
            active=sum(r['prefetch'] for r in outstanding.values())
            if active>=budget:
                st['retry_window_stalls']+=int(from_event);break
            pending_candidates.popleft()
            if enqueue(p,True):
                wave_admitted+=1;st['retry_event_issued']+=int(from_event)
                st['max_retry_wave_admitted']=max(st['max_retry_wave_admitted'],wave_admitted)
                st['max_spec_outstanding']=max(st['max_spec_outstanding'],active+1)
        assert wave_admitted<=budget
    def progress():
        nonlocal ready_sequence
        # Demand-priority admission, then speculative FIFO. Pending buffer hits
        # are protected, so an older FIFO victim can stall a subsequent sense.
        protected={p for p,r in outstanding.items() if r['state']!='pending' or p in buffers[r['bank']]}
        pending=sorted((r for r in outstanding.values() if r['state']=='pending'),key=lambda r:(r['page'] not in required,r['page'] not in buffers[r['bank']],r['bank'],r['seq']))
        for r in pending:
            p,b=r['page'],r['bank']; ch=b%c.channels
            if credits[ch]>=c.credits: continue
            if p in buffers[b]:
                r['state']='ready';r['ready_order']=ready_sequence;ready_sequence+=1; credits[ch]+=1; st['bank_hits']+=1; protected.add(p)
                if p in required: useful(origins.get(p))
            elif b not in sensing:
                if len(buffers[b])==c.slots:
                    victim=buffers[b][0]
                    if victim in protected: continue
                    buffers[b].popleft(); old=origins.pop(victim,None)
                    if old and victim not in host and victim not in outstanding: old['retired']=True
                    st['bank_evictions']+=1; st['prefetch_bank_evictions']+=int(r['prefetch'])
                buffers[b].append(p); origins[p]=r; protected.add(p)
                r['state']='sensing'; r['sense']=True; credits[ch]+=1; sensing.add(b)
                st['senses']+=1; st['prefetch_senses']+=int(r['prefetch'])
                heapq.heappush(events,(now+c.sense_us,0,b,p,r))
        ready=sorted((r for r in outstanding.values() if r['state']=='ready'),key=lambda r:(r['page'] not in required,r['ready_order']))
        for r in ready:
            ch=r['bank']%c.channels
            if ch in transferring: continue
            transferring.add(ch);r['state']='transfer'
            heapq.heappush(events,(now+c.page_bytes/c.channel_bytes_per_us,1,r['bank'],r['page'],r))
    def step():
        nonlocal now, ready_sequence
        assert events, 'scheduler deadlock'
        event_time,kind,_,_,r=heapq.heappop(events)
        delta=event_time-now
        demand_banks={bank(p) for p in required if outstanding[p]['state']=='pending' and p not in buffers[bank(p)]}
        demand_channels={bank(p)%c.channels for p in required if outstanding[p]['state']=='ready'}
        if any(x['prefetch'] and x['state']=='sensing' and x['bank'] in demand_banks and x['page'] not in required for x in outstanding.values()):
            st['demand_spec_bank_block_us']+=delta
        if any(x['prefetch'] and x['state']=='transfer' and x['bank']%c.channels in demand_channels and x['page'] not in required for x in outstanding.values()):
            st['demand_spec_link_block_us']+=delta
        for b in demand_banks:
            if b not in sensing and len(buffers[b])==c.slots and buffers[b][0] in outstanding and outstanding[buffers[b][0]]['prefetch'] and buffers[b][0] not in required:
                st['demand_spec_slot_pressure_us']+=delta;break
        now=event_time
        p,b=r['page'],r['bank'];ch=b%c.channels
        if kind==0:
            sensing.remove(b);r['state']='ready';r['ready_order']=ready_sequence;ready_sequence+=1
        else:
            transferring.remove(ch);credits[ch]-=1;r['state']='done';r['done']=now
            outstanding.pop(p);st['page_outputs']+=1;st['output_bytes']+=c.page_bytes
            st['prefetch_outputs']+=int(r['prefetch'])
            if p in required: useful(r);required.remove(p)
            if c.host_cache_pages:
                host[p]=r;host.move_to_end(p)
                if len(host)>c.host_cache_pages:
                    oldp,old=host.popitem(last=False)
                    if oldp not in buffers[bank(oldp)] and oldp not in outstanding: old['retired']=True
                    st['host_evictions']+=1
                    st['prefetch_host_evictions']+=int(r['prefetch'])
        if kind==1:refill(True)
        progress()
    def advance(duration):
        nonlocal now
        target=now+duration
        while events and events[0][0]<=target: step()
        now=target
    for wi,pages in enumerate(pagewaves):
        st['retry_abandoned_at_wave_end']+=len(pending_candidates)
        pending_candidates.clear();wave_admitted=0
        current_wave=wi
        st['nonempty_waves']+=bool(pages)
        st['waves']+=1;st['compulsory_pages']+=len(set(pages)-ever);ever.update(pages)
        start=now;required=set()
        for p in pages:
            if p in host:
                st['host_hits']+=1;useful(host[p]);host.move_to_end(p)
            else:
                required.add(p)
                if p in outstanding: st['merged_demand']+=1;useful(outstanding[p])
                else: enqueue(p,False)
        if not required:
            st['full_hit_waves']+=1
            st['full_hit_nonempty_waves']+=bool(pages)
        groups=[list(dict.fromkeys(int(vector_page[v]) for v in g)) for g in predictions[wi]]
        state=dict(outstanding=outstanding,host=host,buffers=buffers,sensing=sensing,now=now)
        prepared=None
        overhead=(query.get('policy_us_by_wave',[c.policy_overhead_us]*len(waves))[wi]
                  if isinstance(query,dict) else c.policy_overhead_us)
        if hasattr(policy,'prepare'):
            prepared,overhead=policy.prepare(wi,pages,groups,state)
        if overhead and policy!='none':
            progress();advance(overhead)
            st['policy_overhead_us']+=overhead
        if prepared is not None:candidates=prepared
        elif callable(policy): candidates=policy(wi,pages,groups,state)
        elif policy=='none': candidates=[]
        elif policy=='oracle': candidates=[p for w in pagewaves[wi+1:wi+1+lookahead] for p in w]
        elif policy in ('ordinary','idle','throttle','phase'):
            candidates=[p for g in groups[:candidate_k] for p in g]
            st['graph_metadata_bytes']+=min(candidate_k,len(groups))*128
        elif policy in ('rank','adaptive','graph','graph_idle'):
            scores=Counter()
            for rank,g in enumerate(groups):
                for p in g: scores[p]+=1./(rank+1)
            if policy in ('graph','graph_idle'):
                frontier=query.get('frontier_predictions',[[] for _ in waves])[wi]
                for g in frontier:
                    for p in set(int(vector_page[v]) for v in g): scores[p]+=frontier_weight
                st['graph_metadata_bytes']+=len(frontier)*128
            st['graph_metadata_bytes']+=len(groups)*128
            candidates=sorted(scores,key=lambda p:(-scores[p],p))
        else: raise ValueError(policy)
        local_budget=budget
        if policy=='phase':
            # Observed usefulness only; no test-future information. Initial width4
            # grows only after >=8 completions and >90% useful completed prefetch.
            completed=[r for r in operations if r['prefetch'] and (r['used'] or r.get('retired',False))]
            if len(completed)<8 or sum(r['used'] for r in completed)/len(completed)<=.9:
                local_budget=min(4,budget)
        if retry_enabled:
            # Snapshot existing eligible addresses in unchanged order. At most
            # budget can ever be admitted this wave, so only that prefix is needed.
            eligible=[]
            for p in dict.fromkeys(candidates):
                p=int(p);b=bank(p)
                if p in required or p in outstanding or p in host:continue
                if c.skip_resident_prefetch and p in buffers[b]:continue
                eligible.append(p)
                if len(eligible)>=local_budget:break
            assert len(eligible)<=256, '1024B pending ID reservation exceeded'
            pending_candidates.extend(eligible)
            st['max_pending_ids']=max(st['max_pending_ids'],len(pending_candidates))
            refill(False)
        else:
            issued=0
            for p in dict.fromkeys(candidates):
                if issued>=local_budget: break
                p=int(p);b=bank(p)
                if c.skip_resident_prefetch and p in buffers[b]: continue
                if p in required or p in outstanding or p in host: continue
                active=sum(r['prefetch'] for r in outstanding.values())
                # Same finite speculative window for every policy, oracle included.
                if active>=local_budget: st['prefetch_rejected']+=1;continue
                if policy in ('idle','adaptive','graph_idle') and (b in sensing or any(r['bank']==b for r in outstanding.values())):
                    st['prefetch_rejected']+=1;continue
                if policy in ('throttle','adaptive','graph_idle') and sum(r['bank']%c.channels==b%c.channels for r in outstanding.values())>=c.credits//2:
                    st['prefetch_rejected']+=1;continue
                issued+=enqueue(p,True)
        st['max_host_pages']=max(st['max_host_pages'],len(host))
        st['max_bank_resident_pages']=max(st['max_bank_resident_pages'],sum(map(len,buffers)))
        progress()
        while required: step()
        st['demand_wait_us']+=now-start
        full_count=query.get('compute_counts',[len(w) for w in waves])[wi]
        early=min(full_count,getattr(policy,'exact_scored_this_wave',0))
        remaining=full_count-early
        exact=distance_cost(remaining,c)
        if exact:advance(exact)
        st['exact_at_barrier_us']+=exact;st['early_exact_vectors']+=early;st['exact_at_barrier_vectors']+=remaining
        compute=c.compute_us_per_wave+c.compute_us_per_vector*(query.get('compute_counts',[len(w) for w in waves])[wi] if isinstance(query,dict) else len(waves[wi]))
        if compute: advance(compute);st['compute_us']+=compute
    st['retry_abandoned_at_query_end']+=len(pending_candidates)
    pending_candidates.clear()
    st['time_us']=now
    st['preparation_us']=preparation_us
    while outstanding: step()
    st['drain_time_us']=now;st['tail_us']=now-st['time_us']
    st['wrong_prefetch']=sum(r['prefetch'] and not r['used'] for r in operations)
    st['wrong_prefetch_senses']=sum(r['prefetch'] and not r['used'] and r['sense'] for r in operations)
    st['wrong_prefetch_bytes']=st['wrong_prefetch']*c.page_bytes
    # Ex-post diagnostic only: no future indices are built/exposed until replay ends.
    last_demand={p:wi for wi,pages in enumerate(pagewaves) for p in pages}
    speculative=[r for r in operations if r['prefetch']]
    never=[r for r in speculative if last_demand.get(r['page'],-1)<=r['issue_wave']]
    future_unused=[r for r in speculative if last_demand.get(r['page'],-1)>r['issue_wave'] and not r['used']]
    st['never_future_prefetch']=len(never)
    st['never_future_prefetch_senses']=sum(r['sense'] for r in never)
    st['never_future_prefetch_bytes']=len(never)*c.page_bytes
    st['future_but_unused_prefetch']=len(future_unused)
    st['future_but_unused_prefetch_senses']=sum(r['sense'] for r in future_unused)
    st['future_but_unused_prefetch_bytes']=len(future_unused)*c.page_bytes
    assert st['wrong_prefetch']==len(never)+len(future_unused)
    st['prefetch_precision']=st['prefetch_useful']/max(1,st['prefetch_issued'])
    assert not events and not any(credits) and not sensing and not transferring
    return dict(st)


def summarize(rows):
    keys=set().union(*(r.keys() for r in rows))
    out={k:float(np.mean([r.get(k,0) for r in rows])) for k in keys}
    out.update(queries=len(rows),p50_us=float(np.quantile([r['time_us'] for r in rows],.5)),p95_us=float(np.quantile([r['time_us'] for r in rows],.95)),p99_us=float(np.quantile([r['time_us'] for r in rows],.99)))
    return out
