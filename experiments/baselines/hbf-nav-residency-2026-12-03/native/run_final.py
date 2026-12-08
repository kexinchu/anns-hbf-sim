"""Remote-only evaluation of calibration-frozen choices; never retunes from test."""
import argparse,json,socket,hashlib
from pathlib import Path
from types import SimpleNamespace
import run_validate as rv

def main():
 assert socket.gethostname().split('.')[0]=='cloudsys02'
 p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);p.add_argument('--phase',choices=['time','trace','events'],default='time');p.add_argument('--arms',default='');args=p.parse_args()
 if args.out.exists():raise RuntimeError('Fresh output required')
 selected=json.loads((args.calibration/'selected.json').read_text())['selected'];alloc=json.loads((args.calibration/'allocations.json').read_text())['configs'];protocol=json.loads((args.calibration/'protocol.json').read_text());a=SimpleNamespace(**protocol['arguments'])
 for k in ['driver','index','pq','query','hot','critical','page','out']:
  setattr(a,k,Path(getattr(a,k)))
 a.gt=args.gt;a.gt_start=0;a.out=args.out;a.out.mkdir(parents=True)
 prereq=json.loads((args.calibration/'semantic_prerequisite.json').read_text());rv.require_semantic(a,Path(prereq['verified_report']))
 freeze=dict(calibration_sha256={f:rv.sha(args.calibration/f) for f in ['selected.json','allocations.json','protocol.json']},choices=selected,allocations=alloc,source_rows=[4608,8704],queries=4096,mean_recall_floor=.96,driver_sha256=rv.sha(a.driver),phase=args.phase,tie_aware='Additional diagnostic only; strict ID quality floor unchanged',limitation='Static cache mechanism comparison; dynamic packed-adjacency cache remains separate baseline requirement')
 rv.dump(a.out/'freeze.json',freeze)
 rows=[]
 names=args.arms.split(',') if args.arms else list(selected)
 for name in names:
  c=selected[name]
  if c.get('qualified') is False:rows.append(dict(arm=name,skipped='No calibration-qualified configuration'));continue
  if not all(rep['recall']>=.965 for rep in c['records']):raise RuntimeError('Unqualified frozen choice')
  env=alloc[name]['environment'];cfgpath=args.calibration/f'cal_{name}_L{c["L"]}_R{c["R"]}'/'config.json'
  original=json.loads(cfgpath.read_text())
  # Driver identity is checked in prerequisite and each invocation; rank hashes are rechecked by run_case.
  if original['driver_sha256']!=rv.sha(a.driver):raise RuntimeError('Driver changed since calibration')
  if original['frozen_extra_inputs']!=rv.frozen_extra_inputs(env):raise RuntimeError('Cache or pivot changed since calibration')
  z=rv.run_case(a,name,env,c['L'],c['R'],4608,4096,a.batch,a.contexts,4*rv.GiB,trace=args.phase=='trace',events=args.phase=='events',reps=3 if args.phase=='time' else 1,warmups=1,allowed_rows=(4608,8704))
  rows.append(dict(arm=name,L=c['L'],R=c['R'],quality_pass=all(rep['recall']>=.96 for rep in z['records']),**z));rv.dump(a.out/'summary.json',rows)
 print('FINAL PASS COMPLETE; failed quality rows remain failures, not retuned',flush=True)
if __name__=='__main__':main()
