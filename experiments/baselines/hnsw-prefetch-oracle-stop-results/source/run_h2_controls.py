import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,time,multiprocessing as mp
from pathlib import Path
import run_oracle_study as T
D=Path(__file__).resolve().parent
if __name__=='__main__':
 f=json.loads((D/'study/frozen_future_selection.json').read_text());jobs={};labels=[]
 for rec in f:
  c=rec['cell'];base=rec['h2']['args']
  for code,flip in [(True,False),(False,True),(True,True)]:
   label='h2_'+('code' if code else 'reclaim')+('_opposite_start' if flip else '_selected_start')
   for seed in [20261119,20261120]:
    a=dict(base,split='confirmation527',seed=seed,limit=None,measure_cycles=4,reclaim_codes=not code)
    if flip:a['oracle_start']='l0_only' if base['oracle_start']=='admission' else 'admission'
    k=T.identity(a);jobs[k]=a;labels.append(dict(label=label,cell=c,closed=False,key=k))
   if c['rate']==24000:
    for seed in [20261119,20261120]:
     a=dict(base,split='confirmation527',seed=seed,limit=None,measure_cycles=2,reclaim_codes=not code,closed_loop=True,rate=1)
     if flip:a['oracle_start']='l0_only' if base['oracle_start']=='admission' else 'admission'
     k=T.identity(a);jobs[k]=a;labels.append(dict(label=label,cell=c,closed=True,key=k))
 T.save(D/'study/h2_controls_frozen_plan.json',dict(labels=labels,jobs=jobs,created_epoch=time.time(),scope='Matched future-h2 targets/horizon/window; cross code storage reservation with early-admission vs L0-only start. All parameters chosen by validation, no test reselection. This isolates initial timing and memory interactions conditional on perfect future information.'))
 index={}
 with mp.get_context('fork').Pool(8) as pool:
  for i,(k,r) in enumerate(pool.imap_unordered(T.one,jobs.values()),1):
   index[k]=r
   if i%4==0:print(i,len(jobs),flush=True)
 T.save(D/'study/h2_controls_index.json',index);print('COMPLETE',flush=True)
