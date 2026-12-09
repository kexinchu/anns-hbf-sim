"""Copy approved workstream assets without deleting sources or changing Git state.

Usage: python scripts/curation/integrate_assets.py --apply
Without --apply this writes a proposed integration manifest only.
"""
import argparse,ctypes,hashlib,json,os,shutil
from pathlib import Path
repo=Path(__file__).resolve().parents[2];root=repo.parent
plan=repo/'docs/curation/2026-12-08';parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def under(base,path):
 p=base/path
 if not p.resolve().is_relative_to(base.resolve()):raise ValueError(f'Escaping path: {path}')
 return p
raw=[]
for owner in ('core','prefetch','layout','gpu','baselines','integration'):
 f=plan/'workstreams'/owner/'manifest.jsonl'
 if not f.exists():raise SystemExit(f'Missing completed manifest: {f}')
 for line in f.read_text().splitlines():
  if line.strip():raw.append(json.loads(line))
seen={};destinations={};records=[];jobs=[]
for r in raw:
 source=r['source'];action=r['action'];rec=dict(r)
 if source in seen:
  if r['sha256']!=seen[source]['sha256']:raise ValueError(f'Conflicting source hash: {source}')
  continue
 seen[source]=r
 if action=='exclude-generated':rec['integration']='excluded-source-retained';records.append(rec);continue
 src=root/source
 external=(action in ('external-artifact','review-required') or r['bytes']>=10*1024**2 or src.suffix.lower() in {'.log','.so','.o','.a','.bin','.cubin','.ptx','.nsys-rep','.ncu-rep','.sqlite','.tgz','.gz','.npz','.npy','.hdf5','.index'})
 target='artifacts/research/'+source if external else r.get('target')
 if not target:raise ValueError(f'Missing target: {source}')
 rec['integration']='local-artifact' if external else 'git-candidate';rec['integrated_target']=target
 if target in destinations and destinations[target]!=r['sha256']:raise ValueError(f'Target collision: {target}')
 destinations[target]=r['sha256'];jobs.append(rec)
def process(rec):
 src=under(root,rec['source']);dst=under(repo,rec['integrated_target'])
 if src.is_symlink():raise ValueError(f'Refuse symlink: {src}')
 if not src.is_file():raise ValueError(f'Missing source: {src}')
 if src.stat().st_size!=rec['bytes'] or digest(src)!=rec['sha256']:raise ValueError(f'Source changed: {src}')
 if args.apply and src.resolve()!=dst.resolve():
  dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():
   if digest(dst)!=rec['sha256']:raise ValueError(f'Refuse overwrite: {dst}')
  else:
   cloned=False
   if os.uname().sysname=='Darwin':
    lib=ctypes.CDLL(None,use_errno=True);cloned=lib.clonefile(os.fsencode(src),os.fsencode(dst),0)==0
   if not cloned:
    if src.stat().st_size+1024**3>shutil.disk_usage(repo).free:raise ValueError(f'Insufficient free space: {src}')
    shutil.copy2(src,dst)
   if digest(dst)!=rec['sha256']:raise ValueError(f'Copy checksum mismatch: {src}')
  rec['copy_verified']=True
 elif args.apply:rec['copy_verified']=True
 return rec
from concurrent.futures import ThreadPoolExecutor,as_completed
with ThreadPoolExecutor(max_workers=6) as pool:
 pending=[pool.submit(process,r) for r in jobs]
 for i,future in enumerate(as_completed(pending),1):
  records.append(future.result())
  if i%1000==0:print(f'CHECK/COPY {i}/{len(jobs)}',flush=True)
records.sort(key=lambda r:r['source']);total=sum(r['bytes'] for r in jobs)
(repo/'manifests').mkdir(exist_ok=True)
name='research-assets.jsonl' if args.apply else 'research-assets-proposed.jsonl'
(repo/'manifests'/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
from collections import Counter
print(json.dumps({'applied':args.apply,'files':len(records),'logical_bytes':total,'states':dict(Counter(r['integration'] for r in records))},indent=2))
