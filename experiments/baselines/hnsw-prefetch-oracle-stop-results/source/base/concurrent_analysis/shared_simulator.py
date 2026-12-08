"""Shared physical HBF/cache/GPU event engine. Remote-only; no latency superposition."""
import socket
HOST=socket.gethostname().lower()
if not (HOST.startswith('cloudsys') or HOST.split('.')[0]=='kexin-server'):raise SystemExit('remote-only experiment')
from collections import Counter,deque,OrderedDict
from dataclasses import dataclass,asdict
import heapq
import numpy as np

@dataclass(frozen=True)
class Config:
    banks:int=256
    channels:int=16
    slots:int=2
    credits:int=32
    sense_us:float=2.72
    page_bytes:int=4096
    channel_bytes_per_us:float=24000.
    host_cache_pages:int=1907
    max_active:int=32
    global_spec_window:int=512
    per_query_spec_window:int=128
    exact_cost_by_count:dict|None=None
    exact_intercept_us:float=0.
    exact_per_vector_us:float=0.
    gpu_mode:str='persistent_serial_lane1'
    gpu_max_batch:int=1
    gpu_lanes:int=1
    coalesce_same_time:bool=True
    measurement_start_us:float|None=None
    measurement_end_us:float|None=None
    record_operations:bool=False
    record_gpu_batches:bool=False
    record_timeline:bool=True
    max_events:int=100000000

def exact_cost(n,c):
    if not n:return 0.
    if c.exact_cost_by_count is None:return c.exact_intercept_us+c.exact_per_vector_us*n
    keys=sorted(map(int,c.exact_cost_by_count));assert n<=keys[-1],('exact curve out of range',n)
    return float(np.interp(n,keys,[c.exact_cost_by_count[str(k)] for k in keys]))

class NullPolicy:
    def prepare(self,*args):return [],0.

def run_stream(queries,requests,vector_page,page_bank,config=Config(),policy_factory=None,gpu_profile=None):
    return Engine(queries,requests,vector_page,page_bank,config,policy_factory,gpu_profile).run()

class Engine:
    def __init__(self,queries,requests,vp,pb,c,factory,gpu_profile):
        assert c.banks%c.channels==0 and c.slots>0 and c.max_active>0
        assert c.gpu_lanes==1,'No measured heterogeneous multi-lane capacity; use one shared GPU'
        assert c.gpu_mode in ('persistent_serial_lane1','dispatch_microbatch_max32')
        if c.gpu_mode=='persistent_serial_lane1':assert c.gpu_max_batch==1
        if c.gpu_mode=='dispatch_microbatch_max32':assert gpu_profile and 1<=c.gpu_max_batch<=32
        self.queries=queries;self.requests=requests;self.vp=vp;self.pb=pb;self.c=c;self.factory=factory;self.gp=gpu_profile
        self.catalog=[[list(dict.fromkeys(int(vp[v]) for v in wave)) for wave in q['demands']] for q in queries]
        self.now=0.;self.seq=0;self.reqseq=0;self.readyseq=0;self.events=[];self.states={};self.pending=deque();self.active=0
        self.host=OrderedDict();self.buffers=[deque() for _ in range(c.banks)];self.origins={};self.inflight={};self.ops=[]
        self.sensing=[None]*c.banks;self.transferring=[None]*c.channels;self.credits=[0]*c.channels
        self.hitq=[[] for _ in range(c.banks)];self.missq=[[] for _ in range(c.banks)];self.bankver=[0]*c.banks
        self.admitq=[[] for _ in range(c.channels)];self.readyq=[[] for _ in range(c.channels)];self.dirty=set()
        self.source_ref_total=0;self.deferred_sources={};self.source_events=[]
        self.spec_active=0;self.spec_by_owner=Counter();self.st=Counter();self.timeline=[];self.gpu_queue=deque();self.gpu_busy=False;self.gpu_dispatch_pending=False;self.hbf_dispatch_pending=False;self.gpu_batches=[]
        self.gpu_count=Counter();self.gpu_time=Counter();self.gpu_sizes=Counter();self.event_count=0
        for order,request in enumerate(requests):
            rr=dict(request);rr.setdefault('request_id',order);rr.setdefault('query_id',queries[rr['query_index']].get('query_id',rr['query_index']))
            assert rr['request_id'] not in self.states
            self.states[rr['request_id']]=dict(record=rr,wi=-1,required=set(),decision_done=False,exact_queued=False,done=False,stats=Counter(),admission_us=None,source_refs={},foreign_bank_intervals=[],foreign_link_intervals=[])
            self.push(float(rr['arrival_us']),3,order,0,'arrival',rr['request_id'])
    def push(self,t,priority,a,b,kind,data):
        assert t>=self.now-1e-8,(kind,t,self.now)
        self.seq+=1;heapq.heappush(self.events,(t,priority,a,b,self.seq,kind,data))
    def sample(self):
        if self.c.record_timeline:self.timeline.append(dict(time_us=self.now,arrived=self.st['arrived'],admitted=self.st['admitted'],completed=self.st['completed'],pending=len(self.pending),active=self.active,inflight=len(self.inflight),gpu_queue_len=len(self.gpu_queue)))
    def demand_key(self,r):
        return (0,r['demand_time']) if r['waiters'] else (1,0.)
    def push_pending(self,r):
        r['version']+=1;b=r['bank'];hit=r['page'] in self.buffers[b]
        r['hit']=hit;heapq.heappush((self.hitq if hit else self.missq)[b],(*self.demand_key(r),r['seq'],r['version'],r['page']))
        self.refresh_bank(b)
    def heap_top(self,heap):
        while heap:
            _,_,_,ver,p=heap[0];r=self.inflight.get(p)
            if r is None or r['state']!='pending' or r['version']!=ver:heapq.heappop(heap)
            else:return r
        return None
    def bank_candidate(self,b):
        hit=self.heap_top(self.hitq[b]);miss=self.heap_top(self.missq[b]);available=[]
        if hit:available.append(hit)
        if miss and self.sensing[b] is None:
            if len(self.buffers[b])<self.c.slots or self.buffers[b][0] not in self.inflight:available.append(miss)
        return min(available,key=lambda r:(*self.demand_key(r),not r['hit'],r['seq'])) if available else None
    def refresh_bank(self,b):
        self.bankver[b]+=1;r=self.bank_candidate(b);ch=b%self.c.channels;self.dirty.add(ch)
        if r:heapq.heappush(self.admitq[ch],(*self.demand_key(r),not r['hit'],b,r['seq'],self.bankver[b],r['page']))
    def push_ready(self,r):
        blocker=self.transferring[r['bank']%self.c.channels]
        if blocker and blocker['prefetch'] and blocker is not r:
            for qid in r['waiters']:
                if blocker['owner']!=qid:
                    self.states[qid]['foreign_link_intervals'].append((self.now,blocker['transfer_start_us']+self.c.page_bytes/self.c.channel_bytes_per_us,blocker['seq']))
        r['version']+=1;ch=r['bank']%self.c.channels
        heapq.heappush(self.readyq[ch],(*self.demand_key(r),r['ready_order'],r['version'],r['page']));self.dirty.add(ch)
    def use(self,r,qid):
        if r is not None:r['users'].add(qid)
    def window_overlap(self,start,duration):
        a=self.c.measurement_start_us;b=self.c.measurement_end_us
        if a is None or b is None:return 0.
        return max(0.,min(start+duration,b)-max(start,a))
    def in_window(self,t):
        return self.c.measurement_start_us is not None and self.c.measurement_start_us<=t<self.c.measurement_end_us
    def hold_source(self,qid,r):
        refs=self.states[qid]['source_refs']
        if r['seq'] in refs:return
        refs[r['seq']]=r;r['source_refs']=r.get('source_refs',0)+1;self.source_ref_total+=1
        assert len(refs)<=32 and self.source_ref_total<=self.c.max_active*32,'bounded raw source retention exceeded'
        self.st['max_source_references']=max(self.st['max_source_references'],self.source_ref_total)
        if self.host.get(r['page']) is not r:self.defer_source(r)
        if self.c.record_operations:self.source_events.append(dict(time_us=self.now,event='hold',request_id=qid,allocation_id=r['seq'],page=r['page']))
    def defer_source(self,r):
        if not r.get('source_refs',0):return
        self.deferred_sources[r['seq']]=r;r['logical_eviction_us']=self.now
        assert len(self.deferred_sources)<=self.c.max_active*32,'deferred-free physical page reserve exceeded'
        self.st['max_deferred_source_pages']=max(self.st['max_deferred_source_pages'],len(self.deferred_sources))
    def release_sources(self,qid):
        refs=self.states[qid]['source_refs']
        for seq,r in refs.items():
            r['source_refs']-=1;self.source_ref_total-=1;r['last_source_release_us']=self.now
            if r['source_refs']==0:self.deferred_sources.pop(seq,None)
            if self.c.record_operations:self.source_events.append(dict(time_us=self.now,event='release',request_id=qid,allocation_id=seq,page=r['page']))
        refs.clear()
    def enqueue(self,p,qid,spec=False):
        if p in self.host:return False
        if not spec:
            b=int(self.pb[p]) if self.pb is not None else p%self.c.banks
            old=self.inflight.get(p);blocker=self.sensing[b]
            if (old is None or old['state']=='pending') and p not in self.buffers[b] and blocker and blocker['page']!=p and blocker['prefetch'] and blocker['owner']!=qid:
                self.states[qid]['foreign_bank_intervals'].append((self.now,blocker['sense_start_us']+self.c.sense_us,blocker['seq']))

        if p in self.inflight:
            r=self.inflight[p]
            if not spec:
                old=bool(r['waiters']);r['waiters'].add(qid);self.use(r,qid)
                if r['owner']!=qid:self.st['cross_query_inflight_merges']+=1;self.states[qid]['stats']['cross_query_inflight_merges']+=1
                self.states[qid]['stats']['merged_demand']+=1
                if not old:
                    r['demand_time']=self.now
                    if r['state']=='pending':self.push_pending(r)
                    elif r['state']=='ready':self.push_ready(r)
            return False
        if spec:
            if self.spec_active>=self.c.global_spec_window or self.spec_by_owner[qid]>=self.c.per_query_spec_window:
                self.st['prefetch_rejected']+=1;self.states[qid]['stats']['prefetch_rejected']+=1;return False
        b=int(self.pb[p]) if self.pb is not None else p%self.c.banks
        r=dict(page=p,bank=b,seq=self.reqseq,state='pending',prefetch=spec,owner=qid,waiters=set() if spec else {qid},users=set() if spec else {qid},demand_time=self.now,issue=self.now,version=0,sense=False)
        self.reqseq+=1;self.inflight[p]=r;self.ops.append(r)
        if spec:self.spec_active+=1;self.spec_by_owner[qid]+=1;self.st['prefetch_issued']+=1;self.states[qid]['stats']['prefetch_issued']+=1
        assert len(self.inflight)<=self.c.global_spec_window+self.c.max_active*32,('read metadata capacity exceeded',len(self.inflight))
        self.st['max_inflight']=max(self.st['max_inflight'],len(self.inflight));self.st['max_spec_inflight']=max(self.st['max_spec_inflight'],self.spec_active)
        self.push_pending(r);return True
    def progress(self):
        if not self.c.coalesce_same_time:return self.progress_now()
        if self.dirty and not self.hbf_dispatch_pending:
            self.hbf_dispatch_pending=True;self.push(self.now,8,0,0,'hbf_dispatch',None)
    def progress_now(self):
        self.hbf_dispatch_pending=False
        # Per-bank eligible heaps avoid scanning/sorting all outstanding reads per event.
        channels=sorted(self.dirty);self.dirty.clear()
        for ch in channels:
            heap=self.admitq[ch]
            while self.credits[ch]<self.c.credits and heap:
                _,_,_,b,_,ver,p=heapq.heappop(heap)
                if ver!=self.bankver[b]:continue
                r=self.inflight.get(p)
                if r is None or r['state']!='pending':continue
                candidate=self.bank_candidate(b)
                if candidate is not r:self.refresh_bank(b);continue
                self.credits[ch]+=1
                if r['hit']:
                    r['state']='ready';r['ready_order']=self.readyseq;self.readyseq+=1;self.st['bank_hits']+=1
                    for qid in r['waiters']:self.use(self.origins.get(p),qid)
                    self.push_ready(r)
                else:
                    if len(self.buffers[b])==self.c.slots:
                        victim=self.buffers[b].popleft();self.origins.pop(victim,None);self.st['bank_evictions']+=1;self.st['prefetch_bank_evictions']+=int(r['prefetch'])
                    self.buffers[b].append(p);self.origins[p]=r;r['state']='sensing';r['sense']=True;self.sensing[b]=r
                    self.st['senses']+=1;self.st['prefetch_senses']+=int(r['prefetch']);self.st['busy_sense_us']+=self.c.sense_us;r['sense_start_us']=self.now
                    self.st['measurement_busy_sense_us']+=self.window_overlap(self.now,self.c.sense_us)
                    self.st['measurement_sense_starts']+=int(self.in_window(self.now))
                    self.push(self.now+self.c.sense_us,0,b,p,'sense',p)
                self.refresh_bank(b)
            if self.transferring[ch] is None:
                heap=self.readyq[ch]
                while heap:
                    _,_,_,ver,p=heapq.heappop(heap);r=self.inflight.get(p)
                    if r is None or r['state']!='ready' or r['version']!=ver:continue
                    r['state']='transfer';self.transferring[ch]=r;duration=self.c.page_bytes/self.c.channel_bytes_per_us
                    self.st['busy_link_us']+=duration;r['transfer_start_us']=self.now
                    self.st['measurement_busy_link_us']+=self.window_overlap(self.now,duration)
                    self.push(self.now+duration,1,r['bank'],p,'transfer',p);break
        # refresh_bank during admissions only creates same-channel candidates; all were processed.
        self.dirty.clear()
    def issue_prefetch(self,qid,pages):
        s=self.states[qid]
        for p in dict.fromkeys(pages):
            if s['wave_issued']>=self.c.per_query_spec_window:break
            p=int(p)
            if p in s['required'] or p in self.inflight or p in self.host:continue
            if self.enqueue(p,qid,True):s['wave_issued']+=1
    def policy_state(self):
        return dict(host=self.host,outstanding=self.inflight,buffers=self.buffers,sensing={b for b,r in enumerate(self.sensing) if r is not None},now=self.now)
    def start_wave(self,qid):
        s=self.states[qid];self.release_sources(qid);q=self.queries[s['record']['query_index']];s['wi']+=1;wi=s['wi']
        if wi>=len(q['demands']):self.finish_query(qid);return
        s.update(wave_start=self.now,required=set(),decision_done=False,exact_queued=False,wave_issued=0)
        s['stats']['waves']+=1
        pages=self.catalog[s['record']['query_index']][wi]
        for p in pages:
            if p in self.host:
                r=self.host[p];self.use(r,qid);self.hold_source(qid,r);self.host.move_to_end(p);s['stats']['host_hits']+=1;self.st['host_hits']+=1
                if r['owner']!=qid:s['stats']['shared_host_hits']+=1;self.st['shared_host_hits']+=1
            else:s['required'].add(p);self.enqueue(p,qid,False)
        if not s['required']:s['raw_ready_time']=self.now
        else:s['raw_ready_time']=None
        policy=s['policy'];state=self.policy_state()
        if hasattr(policy,'preissue'):self.issue_prefetch(qid,policy.preissue(wi,state))
        oldprep=float(getattr(policy,'prep_charged_us',0.));oldscored=int(getattr(policy,'approx_scored_vectors',0))
        groups=[[int(self.vp[v]) for v in g] for g in q.get('predictions',[[] for _ in q['demands']])[wi]]
        post,cost=policy.prepare(wi,pages,groups,state)
        assert getattr(policy,'exact_scored_this_wave',0)==0,'resident-exact credit is not enabled for shared baseline/candidate'
        s['post_candidates']=post;prep=max(0.,float(getattr(policy,'prep_charged_us',0.))-oldprep)
        score=max(0.,float(cost)-prep);s['score_duration']=score;s['needs_score']=score>0 or (self.c.gpu_mode=='dispatch_microbatch_max32' and int(getattr(policy,'approx_scored_vectors',0))>oldscored)
        self.progress()
        if prep>0:self.submit_gpu(qid,'prep',1,prep)
        elif s['needs_score']:self.submit_gpu(qid,'score',len(q.get('frontier_nodes',[[] for _ in q['demands']])[wi]),score)
        else:self.finish_decision(qid)
    def finish_decision(self,qid):
        s=self.states[qid];self.issue_prefetch(qid,s['post_candidates']);s['decision_done']=True
        self.progress();self.maybe_exact(qid)
    def maybe_exact(self,qid):
        s=self.states[qid]
        if s['done'] or not s['decision_done'] or s['required'] or s['exact_queued']:return
        s['exact_queued']=True;s['stats']['hbf_demand_wait_us']+=max(0.,s['raw_ready_time']-s['wave_start'])
        q=self.queries[s['record']['query_index']];n=int(q.get('compute_counts',[len(w) for w in q['demands']])[s['wi']])
        duration=exact_cost(n,self.c)
        if n and (duration>0 or self.c.gpu_mode=='dispatch_microbatch_max32'):self.submit_gpu(qid,'exact',n,duration)
        else:self.start_wave(qid)
    def submit_gpu(self,qid,kind,count,duration):
        self.gpu_queue.append(dict(qid=qid,kind=kind,count=count,enqueue=self.now,serial_us=duration));self.gpu_count[kind]+=1
        self.st['max_gpu_queue']=max(self.st['max_gpu_queue'],len(self.gpu_queue));self.schedule_gpu()
    def schedule_gpu(self):
        if self.gpu_queue and not self.gpu_busy and not self.gpu_dispatch_pending:
            self.gpu_dispatch_pending=True;self.push(self.now,9,0,0,'gpu_dispatch',None)
    def dispatch_gpu(self):
        self.gpu_dispatch_pending=False
        if self.gpu_busy or not self.gpu_queue:return
        kind=self.gpu_queue[0]['kind'];batch=[];remaining=deque()
        for job in self.gpu_queue:
            if job['kind']==kind and len(batch)<self.c.gpu_max_batch:batch.append(job)
            else:remaining.append(job)
        self.gpu_queue=remaining
        if self.c.gpu_mode=='persistent_serial_lane1':duration=batch[0]['serial_us']
        else:
            table=self.gp['services'][kind]['duration_us_by_batch'];sizes=sorted(map(int,table));size=next(x for x in sizes if x>=len(batch));duration=float(table[str(size)])
        self.gpu_busy=True;self.st['gpu_busy_us']+=duration;self.st['measurement_gpu_busy_us']+=self.window_overlap(self.now,duration);self.gpu_time[kind]+=duration;self.gpu_sizes[f'{kind}:{len(batch)}']+=1
        for job in batch:
            stats=self.states[job['qid']]['stats'];stats['gpu_queue_wait_us']+=self.now-job['enqueue'];stats['gpu_service_us']+=duration;stats[f'gpu_{kind}_queue_wait_us']+=self.now-job['enqueue'];stats[f'gpu_{kind}_service_us']+=duration
        if self.c.record_gpu_batches:self.gpu_batches.append(dict(start_us=self.now,end_us=self.now+duration,kind=kind,request_ids=[j['qid'] for j in batch],counts=[j['count'] for j in batch]))
        self.push(self.now+duration,2,0,0,'gpu_done',batch)
    def gpu_done(self,batch):
        self.gpu_busy=False
        for job in batch:
            qid=job['qid'];kind=job['kind'];s=self.states[qid]
            if kind=='prep':self.submit_gpu(qid,'score',0,s['score_duration'])
            elif kind=='score':self.finish_decision(qid)
            else:self.start_wave(qid)
        self.schedule_gpu()
    def arrival(self,qid):
        self.st['arrived']+=1;self.pending.append(qid);self.admit_queries();self.sample()
    def admit_queries(self):
        while self.pending and self.active<self.c.max_active:
            qid=self.pending.popleft();s=self.states[qid];s['admission_us']=self.now;s['policy']=self.factory(self.queries[s['record']['query_index']],s['record']['query_index'],qid) if self.factory else NullPolicy()
            self.active+=1;self.st['admitted']+=1;self.st['max_active']=max(self.st['max_active'],self.active);self.start_wave(qid)
    def finish_query(self,qid):
        s=self.states[qid];s['done']=True;s['completion_us']=self.now;self.active-=1;self.st['completed']+=1;self.st['last_completion_us']=self.now
        self.sample();self.admit_queries()
    def sense_done(self,p):
        r=self.inflight[p];b=r['bank'];assert self.sensing[b] is r;self.sensing[b]=None;r['state']='ready';r['ready_order']=self.readyseq;self.readyseq+=1
        self.push_ready(r);self.refresh_bank(b);self.progress()
    def transfer_done(self,p):
        r=self.inflight[p];b=r['bank'];ch=b%self.c.channels;assert self.transferring[ch] is r
        self.transferring[ch]=None;self.credits[ch]-=1;self.inflight.pop(p);r['state']='done';r['done']=self.now
        if r['prefetch']:self.spec_active-=1;self.spec_by_owner[r['owner']]-=1
        self.st['page_outputs']+=1;self.st['output_bytes']+=self.c.page_bytes;self.st['measurement_page_outputs']+=int(self.in_window(self.now));self.st['measurement_output_bytes']+=self.c.page_bytes*int(self.in_window(self.now));self.st['prefetch_outputs']+=int(r['prefetch'])
        if self.c.host_cache_pages:
            self.host[p]=r;self.host.move_to_end(p)
            if len(self.host)>self.c.host_cache_pages:
                oldp,oldr=self.host.popitem(last=False);self.defer_source(oldr);self.st['host_evictions']+=1
        ready=[]
        for qid in sorted(r['waiters']):
            s=self.states[qid]
            if p in s['required']:
                self.use(r,qid);self.hold_source(qid,r);s['required'].remove(p)
                if not s['required']:s['raw_ready_time']=self.now;ready.append(qid)
        self.refresh_bank(b);self.dirty.add(ch);self.progress()
        for qid in ready:self.maybe_exact(qid)
    def run(self):
        while self.events:
            t,_,_,_,_,kind,data=heapq.heappop(self.events);self.now=t;self.event_count+=1
            assert self.event_count<=self.c.max_events,'event safety limit reached; no censored completion is silently discarded'
            if kind=='arrival':self.arrival(data)
            elif kind=='sense':self.sense_done(data)
            elif kind=='transfer':self.transfer_done(data)
            elif kind=='hbf_dispatch':self.progress_now()
            elif kind=='gpu_dispatch':self.dispatch_gpu()
            elif kind=='gpu_done':self.gpu_done(data)
        assert self.st['completed']==len(self.requests),(self.st['completed'],len(self.requests),'unfinished queries')
        assert not self.inflight and not self.gpu_queue and not self.gpu_busy and not any(self.credits)
        assert self.source_ref_total==0 and not self.deferred_sources,'raw source refs not released'
        self.st['drain_end_us']=self.now;self.st['events']=self.event_count
        specs=[r for r in self.ops if r['prefetch']]
        self.st['physical_prefetch_reads']=len(specs)
        self.st['owner_unused_prefetch']=sum(r['owner'] not in r['users'] for r in specs)
        self.st['other_query_used_prefetch']=sum(any(u!=r['owner'] for u in r['users']) for r in specs)
        self.st['owner_unused_but_other_used_prefetch']=sum(r['owner'] not in r['users'] and bool(r['users']) for r in specs)
        self.st['globally_unused_prefetch']=sum(not r['users'] for r in specs)
        self.st['globally_unused_prefetch_senses']=sum(not r['users'] and r['sense'] for r in specs)
        self.st['globally_unused_prefetch_bytes']=self.st['globally_unused_prefetch']*self.c.page_bytes
        self.st['globally_unused_spec_sense_us']=self.st['globally_unused_prefetch_senses']*self.c.sense_us
        self.st['globally_unused_spec_link_us']=self.st['globally_unused_prefetch']*self.c.page_bytes/self.c.channel_bytes_per_us
        self.st['measurement_globally_unused_spec_sense_us']=sum(self.window_overlap(r['sense_start_us'],self.c.sense_us) for r in specs if not r['users'] and r['sense'])
        self.st['measurement_globally_unused_spec_link_us']=sum(self.window_overlap(r['transfer_start_us'],self.c.page_bytes/self.c.channel_bytes_per_us) for r in specs if not r['users'])
        def union_time(intervals):
            total=0.;end=-float('inf')
            for a,b,_ in sorted(intervals):
                total+=max(0.,b-max(a,end));end=max(end,b)
            return total
        rows=[]
        for qid,s in self.states.items():
            for label in ['bank','link']:
                spans=s['foreign_'+label+'_intervals']
                s['stats']['foreign_spec_inservice_'+label+'_block_us']=union_time(spans)
                s['stats']['globally_unused_foreign_spec_'+label+'_block_us']=union_time([v for v in spans if not self.ops[v[2]]['users']])

            row=dict(s['record']);row.update(s['stats']);row.update(admission_us=s['admission_us'],completion_us=s['completion_us'],response_us=s['completion_us']-s['record']['arrival_us'],service_response_us=s['completion_us']-s['admission_us'],admission_wait_us=s['admission_us']-s['record']['arrival_us'])
            for k in ('gpu_queue_wait_us','gpu_service_us','hbf_demand_wait_us','host_hits','shared_host_hits','cross_query_inflight_merges'):row.setdefault(k,0.)
            rows.append(row)
        result=dict(requests=rows,global_stats=dict(self.st),timeline=self.timeline,config=asdict(self.c),gpu_kind_tasks=dict(self.gpu_count),gpu_kind_busy_us=dict(self.gpu_time),gpu_batch_histogram=dict(self.gpu_sizes),gpu_batches=self.gpu_batches,host=HOST)
        result['global']=result['global_stats']
        if self.c.record_operations:result['operations']=[{**r,'waiters':sorted(r['waiters']),'users':sorted(r['users'])} for r in self.ops];result['source_events']=self.source_events
        return result
