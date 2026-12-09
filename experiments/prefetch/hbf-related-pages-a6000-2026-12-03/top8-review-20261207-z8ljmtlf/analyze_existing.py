import json,collections,itertools,hashlib
from pathlib import Path
src=Path('/dev/shm/hbf-fused-top8-v23-20261207');out=Path(__file__).resolve().parent
aggregate={};packets=[]
for B in [1,8]:
 for mode in [0,10,12]:
  z=collections.Counter();tails=[];holds=[];rejectexamples=[]
  for rep in [0,1]:
   prefix=f'full-b{B}-r{rep}'
   sigs={}
   if mode:
    for d in map(json.loads,open(src/(prefix+'-waves.jsonl'))):
     if d['mode']==mode and d['event']=='fresh_signal':sigs[d['query'],d['t_ps']]=d
   for q0 in range(5000,5032,B):
    f=src/f'{prefix}-ledger-b{B}-q{q0}-m{mode}.jsonl';remaining=[0]*B;batch=None;children={};jobs={}
    z['queries']+=B;z['bursts']+=1
    for t,group in itertools.groupby(map(json.loads,open(f)),key=lambda d:d['t_ps']):
     events=list(group);accepted=collections.defaultdict(list);rejected=collections.defaultdict(list);scored=set()
     for e in events:
      ev=e['event'];s=e['slot'];v=e['value']
      if ev=='wave_known':remaining[s]=v
      elif ev=='gpu_batch_start':batch=t;children={};jobs={}
      elif ev=='gpu_measured_span':pure_end=t+v
      elif ev=='gpu_child_span':children[s]=t+v
      elif ev=='score_start':
       if s not in jobs:jobs[s]=[0,t+v-children[s]]
       jobs[s][0]+=1
      elif ev=='score_done':remaining[s]-=1;scored.add(s)
      elif ev=='fresh_propose':accepted[s].append(e['page'])
      elif ev=='reject':rejected[s].append(e['page'])
      elif ev=='gpu_batch_done':
       assert t>=pure_end;tails.append(t-pure_end)
       for n,delay in jobs.values():assert delay>=0;holds.append(delay);z['page_us_held_after_cuda']+=n*delay/1e6
     for s in scored:
      sig=sigs.get((q0+s,t))
      if not sig:continue
      ps=sig['pages'];a=accepted[s];r=rejected[s];assert len(ps)==len(a)+len(r),(f,t,len(ps),len(a),len(r))
      z['score_jobs']+=1;z['proposed']+=len(ps);z['accepted']+=len(a);z['rejected']+=len(r)
      if ps:
       z['nonempty_notifications']+=1;z['final_batch_notifications']+=remaining[s]==0
       if not a:z['zero_admit_notifications']+=1;z['zero_admit_proposals']+=len(ps)
       elif r:
        z['partial_admit_notifications']+=1
        assert sorted(a)==sorted(ps)[:len(a)]
        z['partial_admit_sorted_low_page_id']+=1
       packets.append({'B':B,'mode':mode,'rep':rep,'query':q0+s,'t_ps':t,'remaining_after_score':remaining[s],'proposed':ps,'accepted':a,'rejected':r})
    assert all(v==0 for v in remaining)
  def mean(v):return sum(v)/len(v) if v else 0
  aggregate[f'B{B}-m{mode}']={'counts':dict(z),'gpu_dispatch_host_tail_us_per_burst':sum(tails)/1e6/z['bursts'],'gpu_dispatch_host_tail_us_per_batch':mean(tails)/1e6,'frame_release_delay_after_cuda_us_per_score_job':mean(holds)/1e6,'max_frame_release_delay_after_cuda_us':max(holds,default=0)/1e6}
  print('DONE',B,mode,flush=True)
(out/'existing_trace_analysis.json').write_text(json.dumps(aggregate,indent=2));(out/'packets.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in packets));print(json.dumps(aggregate,indent=2))
