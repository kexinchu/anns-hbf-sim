import json,copy,subprocess
from pathlib import Path
from trace_io import read_trace
import numpy as np
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204')
def validate(events,t,inv,frames,readycap,split):
 held=set();pending={};leases=set();loaded=set();scored=set();admitted=set();started=set();completed=set();epoch=-1;merged=-1;control=set();done=0;last=-1;groups={};issues={};visible=set();released=set();peak=0
 for ep,w in enumerate(t['waves']):
  for v in w['ids']:groups.setdefault((ep,int(inv[v])//3),set()).add(int(v))
 for e in events:
  assert e['t']>=last;last=e['t'];assert e['q']==0
  ev=e['event'];ep=e['epoch'];p=e['page'];rid=e['id'];key=(ep,p)
  if ev=='epoch_known':
   assert ep==epoch+1 and merged==ep-1;assert set(map(int,t['waves'][ep]['parents']))<=admitted;epoch=ep
  elif ev=='control_done':assert ep==epoch;control.add(ep)
  elif ev=='issue':
   assert ep==epoch and ep in control and rid not in issues and p not in loaded and p in t['waves'][ep]['fresh'];issues[rid]=key;pending[rid]=key;held.add(rid);leases.add(rid);assert len(held)<=frames and len(pending)<=frames and len(leases)<=readycap;peak=max(peak,len(leases))
  elif ev=='read_done':assert pending.pop(rid)==key
  elif ev=='frame_ready':
   assert rid in held and rid not in pending and issues[rid]==key and p not in loaded;loaded.add(p);visible.add(rid);assert len(loaded)*4096<=256<<20
  elif ev=='frame_release':
   assert rid in held and rid in visible and (split or key in completed);held.remove(rid);released.add(rid)
  elif ev=='score_start':
   assert p in loaded and key not in started and key not in completed and e['value']==len(groups[key]);started.add(key)
   if rid:assert rid in leases and rid in visible and (not split or rid in released)
  elif ev=='score_done':
   assert key in started and key not in completed and not (groups[key]&scored);started.remove(key);completed.add(key);scored|=groups[key];assert e['value']==len(groups[key])
  elif ev=='lease_release':assert rid in leases and key in completed;leases.remove(rid)
  elif ev=='merge_start':assert all(k in completed for k in groups if k[0]==ep)
  elif ev=='merge_done':assert ep==merged+1;merged=ep
  elif ev=='nav_admit':assert rid in scored and rid not in admitted and rid in t['waves'][ep]['nav'];admitted.add(rid)
  elif ev=='query_done':assert merged==len(t['waves'])-1 and len(scored)==t['stats'][2];done+=1
 assert done==1 and not held and not pending and not leases and not started
 assert len(loaded)==t['stats'][0]
 return dict(peak_leases=peak,pass_=True)
def run(trace,invpath,cost,dest,split,frames=32,readycap=128):
 dest.mkdir(parents=True,exist_ok=True);lst=dest/'trace.list';lst.write_text(str(trace)+'\n')
 cmd=[str(P/'replay'),str(lst),str(invpath),str(dest/'result.jsonl'),str(dest/'ledger.jsonl'),'1',str(frames),'1',str(cost),'2720000','1','256',str(min(32,frames)),str(split),str(readycap)]
 (dest/'command.json').write_text(json.dumps(cmd));
 existing=(dest/'result.jsonl').read_text().splitlines() if (dest/'result.jsonl').exists() else []
 complete=len(existing)==2 and json.loads(existing[-1]).get('summary',False)
 if not complete:
  with (dest/'run.log').open('w') as f:r=subprocess.run(['nice','-n','19']+cmd,stdout=f,stderr=f,timeout=1800)
  assert r.returncode==0,(dest,(dest/'run.log').read_text()[-1000:])
 events=[json.loads(l) for l in (dest/'ledger.jsonl').open()];t=read_trace(trace);inv=np.memmap(invpath,'u4',mode='r');check=validate(events,t,inv,frames,readycap,split)
 records=[json.loads(l) for l in (dest/'result.jsonl').open()];assert len(records)==2 and records[1]['HBM_write_bytes']==records[0]['pages']*4096
 issues={};known={};commit={}
 for e in events:
  if e['event']=='issue':issues.setdefault(e['epoch'],e['t'])
  if e['event']=='epoch_known':known[e['epoch']]=e['t']
  if e['event']=='merge_done':commit[e['epoch']]=e['t']
 result=dict(check=check,query=records[0],summary=records[1],first_request_ps=issues,epoch_known_ps=known,merge_done_ps=commit)
 (dest/'PASS.json').write_text(json.dumps(result,indent=2));return result

def small():
 out=P/'small';out.mkdir(exist_ok=True);cost=out/'cost.txt';cost.write_text('S 1 1000000\nS 96 96000000\nM 1 1000000\nM 4096 1000000\nC 1 1000000\nC 4096 1000000\n');rows=[];proof=None
 for mode in ['A','Ac','B','C']:
  for frames in [1,4,16]:
   for split in [0,1]:
    name=f'{mode}_f{frames}_s{split}';trace=V/'events_small'/f'{mode}-0.bin';invpath=V/'events_small/inverse.bin';dest=out/name;row=run(trace,invpath,cost,dest,split,frames,frames*4);rows.append(dict(name=name,**row))
    if mode=='Ac' and frames==4 and split:proof=(dest,trace,invpath)
 dest,tr,ip=proof;events=[json.loads(l) for l in (dest/'ledger.jsonl').open()];t=read_trace(tr);inv=np.memmap(ip,'u4',mode='r');neg=[]
 for event in ['frame_ready','frame_release','lease_release','score_done','read_done','merge_done']:
  bad=copy.deepcopy(events);bad.pop(next(i for i,e in enumerate(bad) if e['event']==event))
  try:validate(bad,t,inv,4,16,1)
  except (AssertionError,KeyError):neg.append(event)
  else:raise AssertionError('mutation accepted '+event)
 bad=copy.deepcopy(events);idx=next(i for i,e in enumerate(bad) if e['event']=='frame_release');r=bad.pop(idx);idx=next(i for i,e in enumerate(bad) if e['event']=='frame_ready' and e['id']==r['id']);bad.insert(idx,r)
 try:validate(bad,t,inv,4,16,1)
 except (AssertionError,KeyError):neg.append('release_before_visibility')
 else:raise AssertionError('early release accepted')
 (P/'EVENT_GATE.json').write_text(json.dumps(dict(pass_=True,cases=len(rows),rejected_mutations=neg,rows=rows),indent=2));print('EVENT GATE PASS',len(rows),len(neg),flush=True)
if __name__=='__main__':small()
