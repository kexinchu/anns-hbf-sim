"""Bounded remote CPU screen on already exposed64. No new query/raw/GPU reads."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import hashlib,heapq,json,resource,signal,socket,time
from collections import deque
from pathlib import Path
import numpy as np

def replay(pages,initial,banks=256,channels=16,tr=2.72,bw=24000.,credits=32):
    """FIFO two tags; hits do not promote; only drained oldest tag may be replaced.
    Target initial hits are requested first, same policy for every arm.
    Full4096 responses, empty initial queues, no GPU retained-payload cache.
    """
    tags=[deque(x) for x in initial];assert len(tags)==banks
    assert all(len(x)<=2 and all(p%banks==b for p in x) for b,x in enumerate(tags))
    target=set(map(int,pages));hits=target&set(p for x in tags for p in x)
    waiting=[deque() for _ in range(banks)]
    for b in range(banks):waiting[b].extend(p for p in tags[b] if p in hits)
    for p in map(int,pages):
        if p not in hits:waiting[p%banks].append(p)
    active=[set() for _ in range(banks)];busy=[False]*banks
    live=[0]*channels;cbusy=[False]*channels;ready=[deque() for _ in range(channels)]
    events=[];serial=0;senses=0;done=0.;completed=0
    def push(t,kind,p):
        nonlocal serial
        serial+=1;heapq.heappush(events,(t,serial,kind,p))
    def transfer(c,t):
        if ready[c] and not cbusy[c]:
            p=ready[c].popleft();cbusy[c]=True;push(t+4096/bw,'transfer',p)
    def issue(b,t):
        nonlocal senses
        c=b%channels
        if not waiting[b] or live[c]>=credits or len(active[b])>=2:return False
        p=waiting[b][0]
        hit=p in tags[b]
        if not hit:
            if busy[b]:return False
            if len(tags[b])==2 and tags[b][0] in active[b]:return False
            if len(tags[b])==2:tags[b].popleft()
            tags[b].append(p);busy[b]=True;senses+=1
        waiting[b].popleft();active[b].add(p);live[c]+=1
        if hit:ready[c].append(p);transfer(c,t)
        else:push(t+tr,'sense',p)
        return True
    for b in range(banks):
        while issue(b,0.):pass
    while events:
        t,_,kind,p=heapq.heappop(events);b=p%banks;c=b%channels
        if kind=='sense':
            busy[b]=False;ready[c].append(p);transfer(c,t)
            while issue(b,t):pass
        else:
            cbusy[c]=False;active[b].remove(p);live[c]-=1;done=t;completed+=1
            transfer(c,t)
            for bb in range(c,banks,channels):
                while issue(bb,t):pass
    assert completed==len(target) and senses==len(target)-len(hits)
    return dict(H_us=done,senses=senses,hits=len(hits),tags=[list(x) for x in tags])

def main():
    assert socket.gethostname()=='kexin-server'
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(120,120));signal.alarm(120)
    R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
    A=R/'resident6/partial_adc64_cpu_audit_v1';D=R/'resident6/bank_state_dev_v1'
    assert not D.exists();D.mkdir();start=time.monotonic()
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[A/'complete.json',R/'resident6/partial_adc64_v1/manifest.json',R/'legacy_simulate.py',Path(__file__)]
    binding={str(p):sha(p) for p in files}
    a=json.loads(files[0].read_text());m=json.loads(files[1].read_text());assert a['complete']
    qids=m['query_ids'];assert len(qids)==len(set(qids))==64
    lookup={(x['qid'],x['depth'],x['R']):x for x in a['rows']}
    protocol=dict(source_sha256=sha(__file__),input_sha256=binding,query_order=qids,
      reference_arm=[8,50000],tags='FIFO2/no hit promotion/no lease',target_order='initial hits then sorted misses',
      admission='oldest protected tag cannot be overwritten',background='previous reference query complete; no backlog',
      counterfactual='all nine arms clone same initial state; only reference arm commits prefix',
      states=['invalidate-on-retire/cold','retain-last2-until-overwrite'],
      resources=dict(banks=256,channels=16,slots=2,pagecredits_per_channel=32,tr_us=2.72,channel_bytes_per_us=24000,full_response_bytes=4096),
      scope='Previously exposed64 replay order, not natural arrival evidence. Zero-cost perfect tag knowledge, no GPU cache. No fitted state policy or heldout claim.')
    (D/'protocol.json').write_text(json.dumps(protocol,indent=2))
    from legacy_simulate import simulate
    # Independent legacy cold reference plus manually soluble hit/eviction cases.
    for ps in ([0],[0,1,2],[0,2,4,1,3,5]):
        got=replay(ps,[[],[]],banks=2,channels=1,tr=2,bw=4096,credits=32)
        ref=simulate([{p:4096 for p in ps}],banks=2,channels=1,tr=2,cbw=4096,slots=2,full=True,outstanding=32)
        assert abs(got['H_us']-ref['service_us'])<1e-9
    assert replay([0,1],[[0,1]],banks=1,channels=1,tr=2,bw=4096)['H_us']==2
    assert replay([0,1,2],[[0,1]],banks=1,channels=1,tr=2,bw=4096)['H_us']==4
    state=[[] for _ in range(256)];rows=[];validated=0
    for qi in qids:
        next_state=None;armsets={}
        for depth in (4,6,8):
            for k in (20000,50000,100000):
                prior=lookup[qi,depth,k];path=A/'arms'/f'q{qi}_d{depth}_r{k}.npz'
                assert sha(path)==prior['artifact_sha256'];binding[str(path)]=sha(path)
                z=np.load(path);pages=z['pages'];assert len(pages)==prior['raw_pages'] and np.all(pages[1:]>pages[:-1])
                armsets[depth,k]=set(map(int,pages))
                if validated<3:
                    cold=replay(pages,[[] for _ in range(256)])
                    assert abs(cold['H_us']-prior['hbf_service_us'])<1e-7;validated+=1
                hits=armsets[depth,k]&set(p for bank in state for p in bank)
                if hits:
                    warm=replay(pages,state)
                else:
                    tags=[deque(bank,maxlen=2) for bank in state]
                    for p in map(int,pages):tags[p%256].append(p)
                    warm=dict(H_us=prior['hbf_service_us'],senses=len(pages),hits=0,tags=[list(x) for x in tags])
                rows.append(dict(qid=qi,depth=depth,R=k,pages=len(pages),initial_hits=warm['hits'],
                    cold_H_us=prior['hbf_service_us'],warm_H_us=warm['H_us'],sense_saved=warm['hits'],
                    state_sha256=hashlib.sha256(json.dumps(state).encode()).hexdigest(),strict_recall=prior['strict_recall']))
                if (depth,k)==(8,50000):next_state=warm['tags']
        for depth in (4,6,8):assert armsets[depth,20000]<=armsets[depth,50000]<=armsets[depth,100000]
        state=next_state;assert state is not None
    summary={}
    for d in (4,6,8):
        for k in (20000,50000,100000):
            rr=[r for r in rows if r['depth']==d and r['R']==k]
            summary[f'd{d}_r{k}']=dict(mean_hits=float(np.mean([r['initial_hits'] for r in rr])),max_hits=max(r['initial_hits'] for r in rr),
                hit_queries=sum(r['initial_hits']>0 for r in rr),mean_saving_us=float(np.mean([r['cold_H_us']-r['warm_H_us'] for r in rr])),
                max_saving_us=max(r['cold_H_us']-r['warm_H_us'] for r in rr),mean_warm_H_us=float(np.mean([r['warm_H_us'] for r in rr])))
    # Frozen-arm state effects bound possible perquery regret improvement by cost-range variation.
    ranges=[]
    for q in qids:
        savings=[r['cold_H_us']-r['warm_H_us'] for r in rows if r['qid']==q]
        ranges.append(max(savings)-min(savings))
    for p,h in binding.items():assert sha(p)==h
    result=dict(complete=True,input_sha256=binding,summary=summary,rows=rows,
       mean_state_action_saving_range_us=float(np.mean(ranges)),
       interpretation='Range of state-induced action cost shifts; oracle information-only improvement ceiling when same feasible global quality action set is compared under cold vs warm objectives, not policy E2E.',
       elapsed_s=time.monotonic()-start)
    (D/'complete.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(complete=True,summary=summary,mean_state_action_saving_range_us=result['mean_state_action_saving_range_us'],elapsed_s=result['elapsed_s'])),flush=True)
if __name__=='__main__':main()
