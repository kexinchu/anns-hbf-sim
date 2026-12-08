import json,copy,subprocess
from pathlib import Path
import numpy as np
from trace_io import read_trace
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204')
def validate(es,t,inv,frames,cap,split,goal):
 groups={};fresh=set()
 for ep,w in enumerate(t['waves']):
  fresh|={(ep,int(p)) for p in w['fresh']}
  for v in w['ids']:groups.setdefault((ep,int(inv[v])//3),set()).add(int(v))
 held=set();leases=set();reserve={};issued={};done_read=set();visible=set();pub=set();ready_ids=set();released=set();scored=set();admitted=set();score_started=set();completed=set();fifo=[];epoch=-1;merged=-1;controlled=set();merge_active=False;last=-1;finished=False;batch=[];ops={};dispatch=[];prepared=set();cta_due={};cta_done=set();observed=set();live_batch=set();slots={};slot_for={};scan_start=None;scan_seen=set();active_poll=None
 for e in es:
  assert e['q']==0 and e['t']>=last;last=e['t'];ev=e['event'];ep=e['epoch'];page=e['page'];rid=e['id'];key=(ep,page)
  if ev=='epoch_known':assert ep==epoch+1 and merged==ep-1 and set(map(int,t['waves'][ep]['parents']))<=admitted;epoch=ep
  elif ev=='control_done':
   assert ep==epoch;controlled.add(ep);fifo.extend(sorted(k for k in groups if k[0]==ep and k not in fresh))
  elif ev=='reserve_start':
   assert ep==epoch and ep in controlled and key in fresh and rid not in reserve;assert e['value'] not in slots;slots[e['value']]=rid;slot_for[rid]=e['value'];reserve[rid]=key;held.add(rid);leases.add(rid);ops['R',rid]=[e['t'],None];assert len(held)<=frames and len(leases)<=cap
  elif ev=='reserve_done':assert reserve[rid]==key and rid not in issued;ops['R',rid][1]=e['t']
  elif ev=='issue':assert reserve[rid]==key and ops['R',rid][1] is not None and rid not in issued;issued[rid]=key
  elif ev=='read_done':assert issued[rid]==key and rid not in done_read;done_read.add(rid)
  elif ev=='hbm_visible':assert rid in done_read and rid not in visible;visible.add(rid)
  elif ev=='publish_start':assert rid in visible and rid not in pub;pub.add(rid);ops['P',rid]=[e['t'],None]
  elif ev=='publish_done':assert rid in pub and ops['P',rid][1] is None;ops['P',rid][1]=e['t']
  elif ev=='frame_ready':
   assert rid in held and rid not in ready_ids and ops['P',rid][1] is not None;ready_ids.add(rid);fifo.append(key)
  elif ev=='frame_release':assert rid in held and rid in ready_ids and (split or key in completed);held.remove(rid);released.add(rid);assert slots.pop(slot_for[rid])==rid
  elif ev=='batch_dispatch':
   assert not live_batch and not batch and fifo;isfresh=fifo[0] in fresh;prefix=[]
   for k in fifo:
    if (k in fresh)!=isfresh:break
    prefix.append(k)
   assert e['id']==goal and e['value']==len(prefix)
   if isfresh and len(prefix)<goal:assert not(set(reserve)-ready_ids),'premature partial batch'
   batch=prefix[:min(32,frames)];dispatch.append(dict(t=e['t'],pages=len(batch),n=sum(len(groups[k]) for k in batch),fresh=isfresh))
  elif ev=='dispatch_start':
   assert key in batch;ops['D',key]=[e['t'],None]
  elif ev=='dispatch_done':
   assert key in batch and key not in prepared;ops['D',key][1]=e['t'];prepared.add(key)
  elif ev=='score_start':
   assert key in prepared
   assert batch and batch.pop(0)==key and fifo.pop(0)==key and key not in score_started and key not in completed
   if rid:assert rid in ready_ids and rid in leases and (not split or rid in released)
   assert e['value']==len(groups[key]);score_started.add(key);live_batch.add(key)
  elif ev=='cta_due':
   assert key in live_batch and key not in cta_due and e['value']>=e['t'];cta_due[key]=e['value']
  elif ev=='cta_done':
   assert key in live_batch and key not in cta_done and cta_due[key]==e['t'];cta_done.add(key)
  elif ev=='batch_end':
   assert live_batch and live_batch<=cta_done;live_batch.clear()
  elif ev=='poll_start':
   assert active_poll is None;active_poll=rid;scan_start=e['t'];scan_seen=(cta_done-observed)&fresh;assert len(scan_seen)==e['value'];ops['O',rid]=[e['t'],None]
  elif ev=='poll_done':
   assert active_poll==rid and e['value']==len(scan_seen);ops['O',rid][1]=e['t'];active_poll=None
  elif ev=='observe_done':
   assert key in scan_seen and key not in observed and active_poll is None;observed.add(key)
  elif ev=='score_done':assert key in cta_done and (key not in fresh or key in observed) and key in score_started and not(groups[key]&scored);score_started.remove(key);scored|=groups[key];completed.add(key)
  elif ev=='lease_release':assert rid in leases and key in completed;leases.remove(rid)
  elif ev=='merge_start':assert not live_batch and not merge_active and all(k in completed for k in groups if k[0]==ep);merge_active=True
  elif ev=='merge_done':assert merge_active and ep==merged+1;merge_active=False;merged=ep
  elif ev=='nav_admit':assert rid in scored and rid not in admitted and rid in t['waves'][ep]['nav'];admitted.add(rid)
  elif ev=='query_done':assert merged==len(t['waves'])-1 and not finished;finished=True
 assert finished and not held and not leases and not score_started and not fifo and not batch and not merge_active and not live_batch and active_poll is None and not slots and cta_done==set(groups) and observed==fresh
 assert len(issued)==t['stats'][0] and len(scored)==t['stats'][2]
 assert set(reserve)==set(issued)==done_read==visible==pub==ready_ids==released
 # Batches share start/end; distinct producer operations must never overlap.
 intervals=sorted(set(tuple(v) for v in ops.values()));assert all(b is not None and b>a for a,b in intervals)
 assert all(intervals[i][1]<=intervals[i+1][0] for i in range(len(intervals)-1))
 return dict(pass_=True,producer_operations=len(intervals),dispatch=dispatch)
def run(trace,ip,cost,dest,split,goal,frames=32,cap=128,scale=1,early=1,lead=None):
 dest.mkdir(exist_ok=True,parents=True);lst=dest/'trace.list';lst.write_text(str(trace)+'\n')
 cmd=[str(P/'replay'),str(lst),str(ip),str(dest/'result.jsonl'),str(dest/'ledger.jsonl'),'1',str(frames),'1',str(cost),'2720000','1','256',str(min(32,frames)),str(split),str(cap),str(goal),str(scale),str(early),str(lead or P/f'lead_s{split}.txt')]
 (dest/'command.json').write_text(json.dumps(cmd))
 with (dest/'run.log').open('w') as f:r=subprocess.run(['nice','-n','19']+cmd,stdout=f,stderr=f,timeout=1800)
 assert r.returncode==0,(dest,(dest/'run.log').read_text()[-1500:])
 es=[json.loads(l) for l in (dest/'ledger.jsonl').open()];t=read_trace(trace);inv=np.memmap(ip,'u4',mode='r');check=validate(es,t,inv,frames,cap,split,goal)
 rs=[json.loads(l) for l in (dest/'result.jsonl').open()];assert len(rs)==2 and rs[1]['HBM_write_bytes']==4096*rs[0]['pages']
 req={};known={}
 for e in es:
  if e['event']=='issue':req.setdefault(e['epoch'],e['t'])
  if e['event']=='epoch_known':known[e['epoch']]=e['t']
 result=dict(query=rs[0],summary=rs[1],check=check,first_request_ps=req,epoch_known_ps=known)
 (dest/'PASS.json').write_text(json.dumps(result,indent=2));return result

def small():
 out=P/'small';out.mkdir(exist_ok=True);cost=out/'cost.txt';lines=['M 1 1000000','M 4096 1000000','C 1 1000000','C 4096 1000000','O 1 100000']
 for p in range(1,33):
  lines += [f'R {p} 100000',f'P {p} 200000',f'D {p} 150000']
  for f in [0,1]:
   for n in range(p,3*p+1):lines.append(f'S {f*100000+p*128+n} {1000000+n*10000}')
 cost.write_text('\n'.join(lines)+'\n');lead=out/'lead.txt';lead.write_text('\n'.join(f'{p} {i} {(p-i-1)*10000}' for p in range(1,33) for i in range(p))+'\n');rows=[];proof=None
 for m in ['A','Ac','B','C']:
  for frames in [1,4,16]:
   for goal in sorted({1,min(4,frames),frames}):
    for split in [0,1]:
     dest=out/f'{m}_f{frames}_g{goal}_s{split}';tr=V/'events_small'/f'{m}-0.bin';ip=V/'events_small/inverse.bin';r=run(tr,ip,cost,dest,split,goal,frames,4*frames,lead=lead);rows.append(dict(name=dest.name,pass_=True))
     if m=='Ac' and frames==4 and goal==4 and not split:proof=(dest,tr,ip)
 dest,tr,ip=proof;events=[json.loads(l) for l in (dest/'ledger.jsonl').open()];t=read_trace(tr);inv=np.memmap(ip,'u4',mode='r');neg=[]
 for name in ['reserve_start','reserve_done','issue','read_done','hbm_visible','publish_start','publish_done','frame_ready','frame_release','dispatch_start','dispatch_done','score_done','lease_release','merge_start','merge_done','cta_due','cta_done','poll_start','poll_done','observe_done','batch_end']:
  bad=copy.deepcopy(events);bad.pop(next(i for i,e in enumerate(bad) if e['event']==name))
  try:validate(bad,t,inv,4,16,0,4)
  except (AssertionError,KeyError,IndexError,TypeError):neg.append(name)
  else:raise AssertionError('accepted mutation '+name)
 (P/'EVENT_GATE.json').write_text(json.dumps(dict(pass_=True,cases=len(rows),negative=neg,rows=rows),indent=2));print('SMALL PASS',len(rows),len(neg),flush=True)
if __name__=='__main__':small()
