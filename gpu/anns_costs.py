"""Sole resident-ANNS cost adapter for the research entry.
Frozen C4 payload includes memory issue, shared stores/loop and barrier.
Nonpayload tables were fitted separately; whole GPU diagnostic is a TARGET only.
"""
import ast,numpy as np
from payload_model import Config,instructions
from payload_model_v4 import KernelEngine
SEEDS=[0,250000,500000,750000]
def payload_stages(d):
 yield False,SEEDS
 for step in d['steps']:
  yield True,step['frontier']
  if step['new']:yield False,step['new']
def job_from_trace(d,cfg,nonpayload,beam,ident,sm=0,arrival_ns=0):
 table={ast.literal_eval(k):{int(n):v for n,v in values.items()} for k,values in nonpayload['nonpayload_stage_table'].items()}
 def compute(stage,n):
  v=table[beam,stage];keys=sorted(v);return float(np.interp(n,keys,[v[k] for k in keys]))
 engine=KernelEngine(cfg)
 for _ in range(3):
  engine.begin_kernel(4)
  for adj,ids in payload_stages(d):engine.stage(instructions(ids,adj))
  engine.end_kernel()
 stages=[];stats={}
 def add(name,kind,cost):stages.append(dict(id=name,kind=kind,service_ns=cost))
 def payload(name,ids,adj):
  v=engine.stage(instructions(ids,adj));add(name,'payload_inclusive',v['ns'])
  for k,n in v['stats'].items():stats[k]=max(stats.get(k,0),n) if k=='max_active' else stats.get(k,0)+n
 add('launch','launch_residual',nonpayload['launch_reset_event_and_unassigned_ns'][str(beam)])
 engine.begin_kernel(4);payload('seed_load',SEEDS,False);add('seed_compute','compute',compute(4,4))
 for i,step in enumerate(d['steps']):
  add(f'{i}:select','compute',compute(0,4 if i==0 else len(d['steps'][i-1]['beam'])))
  payload(f'{i}:graph',step['frontier'],True)
  add(f'{i}:filter','compute',compute(2,len(step['frontier'])*32))
  if step['new']:payload(f'{i}:vectors',step['new'],False)
  add(f'{i}:distance','compute',compute(4,len(step['new'])))
 engine.end_kernel()
 return dict(id=ident,sm=sm,arrival_ns=arrival_ns,stages=stages,counts=stats)

def addressed_job(d,nonpayload,beam,ident,sm=0,arrival_ns=0):
 """No payload service calculation or per-query cache warmup here."""
 table={ast.literal_eval(k):{int(n):v for n,v in values.items()} for k,values in nonpayload['nonpayload_stage_table'].items()}
 def duration(stage,n):
  v=table[beam,stage];keys=sorted(v);return float(np.interp(n,keys,[v[k] for k in keys]))
 stages=[dict(id='launch',kind='launch_residual',service_ns=nonpayload['launch_reset_event_and_unassigned_ns'][str(beam)])]
 def payload(name,ids,adj):stages.append(dict(id=name,kind='payload',streams=instructions(ids,adj)))
 def calc(name,stage,n):stages.append(dict(id=name,kind='compute',service_ns=duration(stage,n)))
 payload('seed_load',SEEDS,False);calc('seed_compute',4,4)
 for i,s in enumerate(d['steps']):
  calc(f'{i}:select',0,4 if i==0 else len(d['steps'][i-1]['beam']));payload(f'{i}:graph',s['frontier'],True);calc(f'{i}:filter',2,len(s['frontier'])*32)
  if s['new']:payload(f'{i}:vectors',s['new'],False)
  calc(f'{i}:distance',4,len(s['new']))
 return dict(id=ident,sm=sm,arrival_ns=arrival_ns,stages=stages)
