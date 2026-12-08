"""Independent accounting and prior-output audit on remote CPU."""
import json,hashlib,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;R=ROOT/'results'
s=json.loads((R/'summary.json').read_text());m=json.loads((R/'manifest.json').read_text())
for paths in [m['input_sha'],m['source_sha']]:
 for p,h in paths.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
prior=json.load(open('/home/kexin/native-anns-timeline-20261118/trace8_v1_trace1_pass0/results.json'))
ref={int(x['qid']):x for x in prior['rows']}
gt=np.memmap('/data/bigann1b-gate/gt.bin','<u4','r',offset=8,shape=(10000,100))
rows=[]
for run in s['runs']:
 for row in run['rows']:
  i=row['request'];q=row['qid'];o=row['output'];old=ref[q]
  assert o['ids']==old['output_ids'] and o['distances']==old['output_distances']
  p=R/f"run{run['run']}_gap{run['gap']}"/f'q{i}_trace.npz';a=np.load(p)
  ev=a['events'];rr=a['record_ready_ns'];w=a['winner_indices'];t=int(rr[w].max())
  unfinished=ev[:,4]>t
  unsubmitted=ev[:,2]>t
  # Backend 2 stamps read_begin immediately BEFORE r.add (SQ preparation),
  # not io_uring_enter or device issue. This is only not-yet-SQ-prepared work.
  assert np.all(ev[:,4]>=ev[:,2])
  rows.append(dict(run=run['run'],gap=run['gap'],qid=q,prior_output_exact=True,
   recall=len(set(o['ids'])&set(map(int,gt[q,:10])))/10,
   bytes_total=int(np.sum(ev[:,7]))*4096,
   bytes_not_complete_at_true_top10=int(np.sum(ev[unfinished,7]))*4096,
   bytes_not_sq_prepared_at_final_top10=int(np.sum(ev[unsubmitted,7]))*4096,
   extents_unfinished=int(unfinished.sum()),extents_not_sq_prepared=int(unsubmitted.sum()),
   estimated_truewinner_gap_ms=row['oracle_remaining_ms'],
   disclaimer='exact top10 within frozen candidate set, not global exact top10; hindsight on observed schedule, not legal stopping or counterfactual runtime; SQ preparation is not kernel/device submission'))
out=dict(complete=True,all_32_outputs_match_prior_full_path=True,rows=rows,aggregate=[])
for run in s['runs']:
 rr=[r for r in rows if r['run']==run['run']];total=sum(r['bytes_total'] for r in rr)
 z=dict(run=run['run'],gap=run['gap'],recall=float(np.mean([r['recall'] for r in rr])),
  fraction_bytes_not_sq_prepared_at_final_top10=sum(r['bytes_not_sq_prepared_at_final_top10'] for r in rr)/total,
  fraction_bytes_unfinished_at_true_top10=sum(r['bytes_not_complete_at_true_top10'] for r in rr)/total)
 out['aggregate'].append(z)
(R/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['aggregate'],indent=2))
