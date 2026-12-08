"""Versioned serial payload C2: no inclusive GPU envelope in memory combination.
GPU nonpayload phases fitted on first16, heldout48 unchanged. HBM assumptions
remain uncalibrated; numerical fit alone cannot accept GDDR6/HBM hardware model.
"""
import argparse,pathlib,json,subprocess,hashlib,time,numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--server',required=True);p.add_argument('--out',required=True);a=p.parse_args()
r=pathlib.Path(a.input);o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=False);pr=json.loads((r/'protocol.json').read_text());qids=pr['qids'];assert len(qids)==64
train=set(pr['calibration_indices']);valid=set(pr['validation_indices']);assert train==set(range(16)) and valid==set(range(16,64))
beams=pr['custom_beams'];data={};table={};overhead={}
def phases(d):
 yield ('compute',4,4,[],d['stage_ns'][0][4])
 for i,step in enumerate(d['steps']):
  tt=d['stage_ns'][i+1];nf=len(step['frontier']);n=len(step['new'])
  yield ('compute',0,4 if i==0 else len(d['steps'][i-1]['beam']),[],tt[0])
  yield ('memory',1,nf,step['frontier'],tt[1])
  yield ('compute',2,nf*32,[],tt[2])
  if n:yield ('memory',3,n,step['new'],tt[3])
  yield ('compute',4,n,[],tt[4])
def allphases(d):
 yield ('memory',3,4,[0,250000,500000,750000],d['stage_ns'][0][3])
 yield from phases(d)
for beam in beams:
 overhead[beam]=[]
 for qi,qid in enumerate(qids):
  d=json.loads((r/f'B2-{beam}-{qid}.json').read_text());data[beam,qid]=d
  if qi not in train:continue
  total=0
  for kind,stage,n,ids,ns in allphases(d):
   total+=ns
   if kind=='compute':table.setdefault((beam,stage),{}).setdefault(n,[]).append(ns)
  overhead[beam].append(max(0,d['diagnostic_gpu_ns']-total))
model={key:{n:float(np.median(xs)) for n,xs in v.items()} for key,v in table.items()};overhead={b:float(np.median(v)) for b,v in overhead.items()}
frozen=dict(schema='resident-c2-serial-payload-v1',fit=qids[:16],validation=qids[16:],nonpayload_stage_table={str(k):v for k,v in model.items()},launch_reset_event_and_unassigned_ns=overhead,memory='unchanged OnlineHbm; hypothetical HBM, NOT A6000 GDDR6',composition='serial payload completion then nonpayload GPU stage; no max with inclusive GPU time',gate=pr['c_gate'],hardware_accepted=False)
(o/'frozen-model.json').write_text(json.dumps(frozen,indent=2));mh=hashlib.sha256((o/'frozen-model.json').read_bytes()).hexdigest()
def pred(beam,stage,n):
 v=model[beam,stage];xx=sorted(v);return int(np.ceil(np.interp(n,xx,[v[x] for x in xx])*1000))
records=[];startwall=time.perf_counter();log=(o/'operations.jsonl').open('w')
for beam in beams:
 proc=subprocess.Popen([a.server,'--serial-stages-v2'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(o/f'server-{beam}.stderr').open('w'),text=True)
 assert proc.stdout.readline().strip()=='READY resident-c-serial-payload-v2'
 now=0
 def compute(ns):
  global now
  proc.stdin.write(f'COMPUTE {ns}\n');proc.stdin.flush();v=proc.stdout.readline().split();assert v==['STEP',str(now),str(now+ns)],v;now+=ns
 for qi,qid in enumerate(qids):
  d=data[beam,qid];beg=now;nonpayload=int(np.ceil(overhead[beam]*1000));compute(nonpayload);memory=0;logical=0
  for kind,stage,n,ids,observed in allphases(d):
   before=now
   if kind=='compute':
    duration=pred(beam,stage,n);compute(duration);nonpayload+=duration
   else:
    stride=128 if stage==1 else 512;offset=512000000 if stage==1 else 0
    proc.stdin.write(' '.join(map(str,[0,stride,n]+[offset+i*stride for i in ids]))+'\n');proc.stdin.flush();v=proc.stdout.readline().split();assert v[0]=='DONE',v
    seq,st,mem,end,bursts,physical=map(int,v[1:]);assert st==now+1 and end==mem and end>st and physical==n*stride
    now=end;memory+=now-before;logical+=physical
   log.write(json.dumps(dict(beam=beam,query=qid,kind=kind,stage=stage,n=n,start_ps=before,end_ps=now,observed_stage_ns=observed))+'\n')
  predicted=now-beg;assert predicted==nonpayload+memory and memory>0
  observed=d['diagnostic_gpu_ns']*1000
  records.append(dict(beam=beam,query=qid,split='fit' if qi in train else 'validation',predicted_ps=predicted,nonpayload_ps=nonpayload,payload_memory_ps=memory,zero_payload_prediction_ps=nonpayload,observed_diagnostic_ps=observed,observed_plain_ps=d['plain_gpu_ns']*1000,logical_bytes=logical,relative_error=abs(predicted-observed)/observed,plain_relative_error=abs(predicted-d['plain_gpu_ns']*1000)/(d['plain_gpu_ns']*1000)))
 proc.stdin.write('QUIT\n');proc.stdin.close();assert proc.wait(timeout=30)==0
log.close();groups=[]
for beam in beams:
 rr=[v for v in records if v['beam']==beam and v['split']=='validation'];err=[v['relative_error'] for v in rr];med=float(np.median(err));p95=float(np.quantile(err,.95));groups.append(dict(beam=beam,median_error=med,p95_error=p95,numerical_gate_pass=med<=.10 and p95<=.20,memory_fraction=sum(v['payload_memory_ps'] for v in rr)/sum(v['predicted_ps'] for v in rr),plain_median_error=float(np.median([v['plain_relative_error'] for v in rr]))))
verdict=dict(overall_accepted=False,groups=groups,model_sha256=mh,nonmasked_memory_checks_pass=True,simulator_wall_seconds=time.perf_counter()-startwall,wall_is_hardware_latency=False,blockers=['OnlineHbm is not calibrated to A6000 GDDR6; no real HBM evidence','CTA phase barriers define serial B2 implementation, not native CAGRA overlap','nonpayload phases include shared-memory and flags/query GDDR6 access; only graph/vector payload belongs to memory model','instrumented globaltimer and stage barriers overhead; device timing diagnostic is not CPU-visible E2E','logical rows omit caches, warp issue and memory-level parallelism'])
(o/'records.json').write_text(json.dumps(records,indent=2));(o/'verdict.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))
