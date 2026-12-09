"""Verify integrated frozen assets; does not execute experiments.

Default checks Git candidates only. --local-artifacts also requires local archives.
Missing external artifacts on a fresh clone are reported, not treated as installed.
"""
import argparse,hashlib,json
from pathlib import Path
repo=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--local-artifacts',action='store_true');p.add_argument('--output',type=Path);args=p.parse_args()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
checked=0;external=0;errors=[]
for line in (repo/'manifests/research-assets.jsonl').open():
 r=json.loads(line);state=r['integration']
 if state not in ('git-candidate','local-artifact'):continue
 if state=='local-artifact' and not args.local_artifacts:external+=1;continue
 rel=r['integrated_target'];f=repo/rel
 if not f.resolve().is_relative_to(repo.resolve()):errors.append({'path':rel,'error':'outside repo'});continue
 expected=r.get('integrated_sha256',r['sha256'])
 if not f.is_file():errors.append({'path':rel,'error':'missing'});continue
 if digest(f)!=expected:errors.append({'path':rel,'error':'hash mismatch'});continue
 checked+=1
out={'checked':checked,'external_not_checked':external,'errors':errors,'scope':'file integrity only; not experiment or hardware validation'}
if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2));raise SystemExit(bool(errors))
