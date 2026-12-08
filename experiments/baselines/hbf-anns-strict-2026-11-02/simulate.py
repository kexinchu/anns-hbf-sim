"""Mechanism screen, not a calibrated HBF/SSD simulator. Units: bytes and us.

Cold batches: per-bank FIFO senses, per-channel FIFO transfers, two pinned page
slots per bank until transfer ends, pipelined egress. Deduplicate all pages in a
batch (optimistic); no persistent cache between batches. No NAND power model.
"""
from pathlib import Path
from collections import defaultdict, deque, Counter
import csv, hashlib, heapq, json, math
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path('/Users/kexin.chu/Github/paper-manager/Ideas/hbf-dac-filtered-2026-10-31/run-10m-q192')
SEED = 20261102

def simulate(queries, banks=256, channels=16, tr=20., cbw=24000.,
             egress=math.inf, host=0., slots=2, full=False, order='fifo', outstanding=1000000):
    """Each query maps page -> useful bytes; page mapping b=p%B, c=b%C.
    Output holds each page until channel transfer completion; downstream egress
    has unbounded staging. Host is additive batch submission/completion overhead.
    No approximate candidate pruning: all supplied pages are mandatory.
    """
    tasks={}
    for qi,q in enumerate(queries):
        for p,n in q.items():
            if p not in tasks: tasks[p]={'q':[], 'bytes':0}
            tasks[p]['q'].append(qi)
            # Upper bound on distinct useful bytes of a shared page, not a
            # claim that vector IDs of different queries are disjoint.
            tasks[p]['bytes']=min(4096,tasks[p]['bytes']+n)
    todo=[deque() for _ in range(banks)]
    for p,t in tasks.items():
        t['bytes']=4096 if full else math.ceil(t['bytes']/64)*64
        todo[p%banks].append(p)
    loads=np.array([len(x) for x in todo])
    channel_bytes=np.zeros(channels)
    for p,t in tasks.items():channel_bytes[(p%banks)%channels]+=t['bytes']
    total=sum(t['bytes'] for t in tasks.values())
    lb=max(float(loads.max(initial=0))*tr,
           float(channel_bytes.max(initial=0))/cbw, total/egress)
    active=[0]*banks; busy=[False]*banks; cbusy=[False]*channels
    ready=[[] for _ in range(channels)]
    inflight=[0]*channels
    events=[]; serial=0; downstream=0.; done=np.zeros(len(queries))
    sense_count=0
    def push(tm,kind,p):
        nonlocal serial
        serial+=1;heapq.heappush(events,(tm,serial,kind,p))
    def issue(b,now):
        nonlocal sense_count
        c=b%channels
        if todo[b] and not busy[b] and active[b]<slots and inflight[c]<outstanding:
            p=todo[b].popleft();active[b]+=1;busy[b]=True;inflight[c]+=1
            sense_count+=1;push(now+tr,'sense',p)
    def transfer(c,now):
        if not cbusy[c] and ready[c]:
            if order=='longest':
                k=max(range(len(ready[c])),key=lambda j:len(todo[ready[c][j]%banks]))
                p=ready[c].pop(k)
            else:p=ready[c].pop(0)
            cbusy[c]=True;push(now+tasks[p]['bytes']/cbw,'transfer',p)
    for b in range(banks):issue(b,0.)
    while events:
        now,_,kind,p=heapq.heappop(events);b=p%banks;c=b%channels
        if kind=='sense':
            busy[b]=False;ready[c].append(p);transfer(c,now);issue(b,now)
        else:
            cbusy[c]=False;active[b]-=1;inflight[c]-=1
            end=max(now,downstream)+tasks[p]['bytes']/egress;downstream=end
            for qi in tasks[p]['q']:done[qi]=max(done[qi],end)
            transfer(c,now)
            # Give every bank in the channel another chance if the outstanding
            # command cap, rather than its local buffer, blocked issuance.
            for bb in range(c,banks,channels):issue(bb,now)
    assert sense_count==len(tasks)
    makespan=float(done.max(initial=0))
    assert makespan+1e-7>=lb
    return dict(service_us=makespan+host,p50_completion_us=float(np.median(done))+host,
                p99_completion_us=float(np.quantile(done,.99))+host,lb_us=lb+host,
                pages=len(tasks),bytes=total,max_bank=int(loads.max(initial=0)),
                imbalance=float(loads.max(initial=0)/max(1,loads.mean())),
                senses=sense_count)

def checks():
    # One page, three pages in one bank, three independent banks, egress bound.
    assert abs(simulate([{0:4096}],banks=1,channels=1,tr=20,cbw=4096)['service_us']-21)<1e-8
    assert abs(simulate([{0:4096,1:4096,2:4096}],banks=1,channels=1,tr=20,cbw=4096)['service_us']-61)<1e-8
    assert abs(simulate([{0:4096,1:4096,2:4096}],banks=3,channels=3,tr=20,cbw=4096)['service_us']-21)<1e-8
    assert simulate([{0:4096},{0:4096}],banks=1,channels=1)['senses']==1
    for seed in range(8):
        r=np.random.default_rng(seed)
        qs=[{int(p):192 for p in r.choice(5000,100,replace=False)} for _ in range(3)]
        a=simulate(qs,slots=1);b=simulate(qs,slots=2)
        assert b['service_us']<=a['service_us']+1e-7
        # Preserve channel membership while permuting banks: technology labels
        # cannot affect completion under this resource-isomorphic relabeling.
        remap=lambda p:(p//256)*256+(p%16)+16*(15-(p%256)//16)
        renamed=[{remap(p):v for p,v in q.items()} for q in qs]
        assert abs(simulate(qs)['service_us']-simulate(renamed)['service_us'])<1e-7
        a=simulate(qs,full=True,egress=7000.,host=8.)
        b=simulate(qs,full=True,tr=60.,cbw=8000.,egress=7000./3,host=24.)
        assert abs(b['service_us']-3*a['service_us'])<1e-7

def write(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_real():
    z=np.load(SOURCE/'candidate_traces.npz')
    meta=json.loads((SOURCE/'query_manifest.json').read_text())
    out=[]
    for q in meta:
        ids=z[f"q{q['qid']}_p512_r512"][:256]
        pages=Counter(int(i)//21 for i in ids) # 21 native 192B records + 64B padding.
        out.append((q['bin'],{p:n*192 for p,n in pages.items()}))
    return out

def main():
    checks();rng=np.random.default_rng(SEED)
    real=load_real()
    synth=[{int(p):384 for p in rng.choice(1_000_000,252,replace=False)} for _ in range(192)]
    workloads={'synthetic252':synth,'yfcc_all':[q for _,q in real],
               'yfcc_bin3':[q for b,q in real if b==3]}
    profiles={
      'fast_full':dict(full=True),
      'fast_useful':dict(full=False),
      'slow_egress_full':dict(full=True,egress=7000.,host=8.),
    }
    rows=[]
    for wn,qs in workloads.items():
      for seed in (17,29,43):
       perm=np.random.default_rng(seed).permutation(len(qs)); qq=[qs[i] for i in perm]
       for batch in (1,8,32,128):
        for start in range(0,len(qq)-batch+1,batch):
         chunk=qq[start:start+batch]
         for profile,kw in profiles.items():
          for slots in (1,2):
           for order in ('fifo','longest'):
            x=simulate(chunk,slots=slots,order=order,**kw)
            rows.append(dict(workload=wn,seed=seed,batch=batch,start=start,profile=profile,
                             slots=slots,order=order,**x))
    write('batch_results.csv',rows)
    # Sensitivity independent of named device profiles: no SSD hardware calibration.
    sweep=[]
    for b in (64,256,1024):
     for tr in (12.,20.,60.):
      for bw in (500.,24000.):
       for slots in (1,2):
        for cap in (1,16,256):
         for batch in (1,8):
          x=simulate(synth[:batch],banks=b,tr=tr,cbw=bw,slots=slots,full=True,outstanding=cap)
          sweep.append(dict(banks=b,tr_us=tr,channel_bw_bytes_us=bw,slots=slots,
                            outstanding_per_channel=cap,batch=batch,**x))
    write('sensitivity.csv',sweep)
    # Batch reuse, train-only static HBM cache, and deliberately optimistic
    # eval-frequency cache oracle. Neither changes candidate output.
    cache=[]
    for wn,qs in workloads.items():
      train=qs[::2];ev=qs[1::2]
      tc=Counter(p for q in train for p in q);ec=Counter(p for q in ev for p in q)
      total=sum(ec.values())
      for capacity in (0,512,4096):
        learned=set(p for p,_ in tc.most_common(capacity));oracle=set(p for p,_ in ec.most_common(capacity))
        residual=[{p:n for p,n in q.items() if p not in learned} for q in ev]
        a=[simulate([q],full=True)['service_us'] for q in ev]
        b=[simulate([q],full=True)['service_us'] for q in residual]
        cache.append(dict(workload=wn,cache_pages=capacity,cache_bytes=capacity*4096,
            train_hit_fraction=sum(ec[p] for p in learned)/total,
            eval_oracle_hit_fraction=sum(ec[p] for p in oracle)/total,
            mean_service_before_us=float(np.mean(a)),mean_service_after_us=float(np.mean(b))))
    write('cache_results.csv',cache)
    summary=[]
    for wn in workloads:
     for batch in (1,8,32,128):
      for profile in profiles:
       r=[x for x in rows if x['workload']==wn and x['batch']==batch and x['profile']==profile and x['slots']==2 and x['order']=='fifo']
       if not r:continue
       summary.append(dict(workload=wn,batch=batch,profile=profile,n_batches=len(r),
        median_service_us=float(np.median([x['service_us'] for x in r])),
        p99_batch_service_us=float(np.quantile([x['service_us'] for x in r],.99)),
        median_service_per_query_us=float(np.median([x['service_us']/batch for x in r])),
        median_gap_to_lb=float(np.median([x['service_us']/x['lb_us'] for x in r])),
        median_imbalance=float(np.median([x['imbalance'] for x in r]))))
    write('summary.csv',summary)
    provenance={
      'seed':SEED,'source':str(SOURCE),'source_trace_sha256':hashlib.sha256((SOURCE/'candidate_traces.npz').read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'real_query_counts':{str(b):sum(bb==b for bb,_ in real) for b in range(4)},
      'real_candidate_policy':'p512_r512 prefix <=256, original IDs, 21x192B padded packing; no recall claims',
      'synthetic':'192 independent queries, 252 uniformly sampled distinct pages each; 384 useful bytes/page',
      'main_parameters':{'banks':256,'channels':16,'sense_us':20,'channel_bytes_per_us':24000,'page_bytes':4096},
      'checks':'analytic one/three-page cases, shared-page coalescing, 8 randomized buffer checks; all executions >= resource lower bound',
      'limitations':['cold batch replay; all candidates already known','not cycle accurate / not power constrained',
       'per-channel buffers/resources abstracted; no AXI timing','no production arrivals or end-to-end GPU runtime',
       'page dedup and shared-output multicast optimistic','no persistent bank cache between batches',
       'no refresh/GC simulation','slow_egress_full is a counterfactual path ablation, not measured SSD',
       'no matched-recall comparison across candidate widths','downstream staging unlimited; actual buffer stalls can be larger']}
    (OUT/'manifest.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps({'batches':len(rows),'sensitivity':len(sweep),'summaries':len(summary),'checks':'passed'}))

if __name__=='__main__':main()
