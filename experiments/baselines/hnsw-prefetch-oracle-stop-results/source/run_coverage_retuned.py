import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,multiprocessing as mp
from pathlib import Path
import run_coverage as Q
D=Path(__file__).resolve().parent;O=D/'coverage_retuned';O.mkdir(exist_ok=True);Q.O=O
if __name__=='__main__':
 p=D/'free_retune/frozen_selection.json';f=json.loads(p.read_text());jobs=[]
 for layout in ['gorder','porder']:
  rec=next(x for x in f if x['cell']['layout']==layout and x['cell']['rate']==16000)
  args=dict(rec['best']['args'])
  args.update(split='confirmation527',limit=64,seed=20261119,warmup_cycles=1,measure_cycles=1,oracle_mode='causal',reclaim_codes=False,instant_prediction=True)
  jobs.append((layout+'_free_retuned_retained',args))
 plan=dict(jobs=jobs,free_retune_selection_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),coverage_adapter_sha256=hashlib.sha256((D/'coverage_adapter.py').read_bytes()).hexdigest(),frozen_adapter_sha256=hashlib.sha256((D/'oracle_adapter.py').read_bytes()).hexdigest())
 (O/'plan.json').write_text(json.dumps(plan,indent=2))
 with mp.get_context('fork').Pool(2) as pool:rows=list(pool.imap(Q.one,jobs))
 (O/'summary.json').write_text(json.dumps(rows,indent=2))
 old=Q.Original.run_case(**jobs[0][1]);obs=json.loads((O/(jobs[0][0]+'.json')).read_text())
 assert json.loads(json.dumps(old['result']))==obs['result']
 (O/'audit.json').write_text(json.dumps(dict(original_result_exact_parity=True,host=socket.gethostname(),runs=2,measured_queries_per_run=64,original_adapter_unchanged=json.loads((D/'ADAPTER_FROZEN.json').read_text())['sha256']==plan['frozen_adapter_sha256']),indent=2))
 lines=['# Coverage of newly retuned free PQ','','Same small diagnostic: first64 confirmation queries,16k nominal QPS,seed20261119,one warmup and one measured cycle. Code retained; selected free-PQ parameters are frozen on validation. Logical targets are before physical window admission. Cold excludes host/inflight at waveentry before prefetch; this is not a physical-hit rate.','',
 '|Layout|Top frontier|Prequeue|Postqueue|Window|Ready gate|Next1 cold page coverage|Next1 cold whole|Next2-only cold pages|Next1+2 cold page coverage|Next1+2 cold whole|','|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
 for (name,args),r in zip(jobs,rows):
  s=args['spec'];a=r['groups']['next1'];b=r['groups']['next2_only'];c=r['groups']['next12']
  lines.append('|'+ '|'.join(map(str,[args['layout'],s['new_k'],s['pre_queue_k'],s['queue_k'],s['budget'],s['skip_ready_frontier']]))+'|'+ '|'.join(f'{100*v:.2f}%' for v in [a['weighted_cold_page_coverage'],a['cold_whole_frontier_fraction'],b['weighted_cold_page_coverage'],c['weighted_cold_page_coverage'],c['cold_whole_frontier_fraction']])+'|')
 lines+=['','Cold proposal first strictly future owner-use distance; per-wave unique logical proposal appearances, not physical reads.','',
 '|Layout|next1|next2|3–8|>8|never|','|---|---:|---:|---:|---:|---:|']
 for (name,args),r in zip(jobs,rows):
  h=r['proposal_lead_cold']['fractions']
  lines.append('|'+args['layout']+'|'+ '|'.join(f'{100*h[k]:.2f}%' for k in ['next1','next2','3_to_8','gt8','never'])+'|')
 lines+=['','The earlier ~61% two-wave cold-target omission applied to the original cost-tuned PQ spec. It must not be generalized to these retuned larger-frontier specs. Cross-configuration cache/ready-gate feedback changes the cold denominator. Event-result parity against the original adapter passes.']
 (O/'COVERAGE_RETUNED.md').write_text('\n'.join(lines))
 print('\n'.join(lines),flush=True)
