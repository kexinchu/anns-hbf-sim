import json,shutil
from pathlib import Path
import numpy as np
from checks import P,V,validate
from trace_io import read_trace
assert json.loads((P/'minimal_order/GPU_COMPLETE.json').read_text())['pass_']
# Finish validation for children whose completed output was waiting on the paused driver.
for dest in (P/'events').iterdir():
 if not (dest/'PASS.json').exists():
  cmd=json.loads((dest/'command.json').read_text());tr=Path((dest/'trace.list').read_text().strip());t=read_trace(tr);inv=np.memmap(cmd[2],'u4',mode='r');es=[json.loads(l) for l in (dest/'ledger.jsonl').open()];check=validate(es,t,inv,32,128,int(cmd[13]),int(cmd[15]));rs=[json.loads(l) for l in (dest/'result.jsonl').open()];assert len(rs)==2
  req={};known={}
  for e in es:
   if e['event']=='issue':req.setdefault(e['epoch'],e['t'])
   if e['event']=='epoch_known':known[e['epoch']]=e['t']
  (dest/'PASS.json').write_text(json.dumps(dict(query=rs[0],summary=rs[1],check=check,first_request_ps=req,epoch_known_ps=known)))
archive=P/'conservative_order';archive.mkdir(exist_ok=False)
for name in ['events','calibration.json','dispatch.json','cost_s0.txt','cost_s1.txt','MANIFEST.json','queue.cu','queue.cubin','gpu.log','GPU_GATE.json','REAL_GATE.json','GPU_COMPLETE.json','matrix.log']:
 shutil.move(str(P/name),str(archive/name))
for f in P.glob('producer_raw*.npy'):shutil.move(str(f),str(archive/f.name))
for name in ['calibration.json','dispatch.json','cost_s0.txt','cost_s1.txt','GPU_GATE.json','REAL_GATE.json','GPU_COMPLETE.json','queue.cubin']:
 shutil.copy(P/'minimal_order'/name,P/name)
for f in (P/'minimal_order').glob('producer_raw*.npy'):shutil.copy(f,P/f.name)
shutil.copy(P/'queue_minimal.cu',P/'queue.cu')
(P/'EXECUTION_REVISION.md').write_text('Conservative acquire/release-RMW plus extra fence branch: all32calibration cases retained under conservative_order; no test queries timed. Final implementation removes redundant fences under per-slot unique ownership, uses acquire/release stores and aggregates producer credits per batch. All numerical/state/concurrent-visibility gates passed again. Final calibration and test grid rerun with the faster compatible implementation; no cost files were changed beneath active simulations.\n')
print('Promoted validated minimal-order implementation; retained32 conservative cases')
