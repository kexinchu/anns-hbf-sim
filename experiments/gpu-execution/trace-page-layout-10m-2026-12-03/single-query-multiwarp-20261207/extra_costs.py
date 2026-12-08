from pathlib import Path
import json,csv,re
P=Path(__file__).resolve().parent/'specialized';actions=json.loads((P/'source_pc.json').read_text());rows=[];details=[]
source=(P/'score.cuh').read_text().splitlines()
store_lines={i+1 for i,l in enumerate(source) if 'partial[(warp-1)' in l}
reduce_lines={i+1 for i,l in enumerate(source) if '+=partial[' in l}
barrier_lines={i+1 for i,l in enumerate(source) if '__syncthreads()' in l}
for a in actions:
 mode=['Ac','B'][a['action']//5];path=['ffma','mma','split2','split4','candidate2'][a['action']%5]
 row=dict(mode=mode,path=path,partial_store_bytes=0,partial_load_bytes=0,partial_shared_wavefronts=0,partial_shared_ideal=0,reduction_thread_fadds=0,extra_barrier_warp_instructions=0)
 for x in a['pcs']:
  if not x['file'].endswith('score.cuh'):continue
  ln=x['line'];s=x['sass'];m=x['metrics'];part=(ln in store_lines and 'STS' in s) or (ln in reduce_lines and 'LDS' in s)
  if part:
   width=16 if '.128' in s else (8 if '.64' in s else (2 if '.U16' in s else 4))
   row['partial_store_bytes' if 'STS' in s else 'partial_load_bytes']+=width*m.get('thread_inst_executed_true',0)
   row['partial_shared_wavefronts']+=m.get('memory_l1_wavefronts_shared',0);row['partial_shared_ideal']+=m.get('memory_l1_wavefronts_shared_ideal',0)
  if ln in reduce_lines and 'FADD' in s:row['reduction_thread_fadds']+=m.get('thread_inst_executed_true',0)
  if ln in barrier_lines and 'BAR.SYNC' in s:row['extra_barrier_warp_instructions']+=m.get('inst_executed',0)
  if ln in store_lines|reduce_lines|barrier_lines:
   details.append(dict(mode=mode,path=path,line=ln,pc=x['pc'],sass=s,**m))
 rows.append(row)
(P/'extra_costs.json').write_text(json.dumps(rows,indent=2));(P/'extra_cost_pcs.json').write_text(json.dumps(details))
print(json.dumps(rows,indent=2))
