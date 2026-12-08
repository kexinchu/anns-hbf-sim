from pathlib import Path
import os,json,hashlib,ast,collections,tarfile
ROOT=Path(__file__).resolve().parents[6]
OUT=Path(__file__).resolve().parent
roots=[ROOT/'trace-page-layout-10m-2026-12-03',*sorted(ROOT.glob('hbf-blockgraph-*'))]
rows=[];exclusions=[];checks={'python_syntax':[],'historical_hash_comparison':[],'archives':[]}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
for root in roots:
 for base,dirs,files in os.walk(root,followlinks=False):
  for d in dirs[:]:
   p=Path(base)/d
   if d in {'build','vendor','.git','__pycache__','.cache','cache'} or d.startswith('single-query-') or p.is_symlink():
    dirs.remove(d);exclusions.append({'source':str(p.relative_to(ROOT)),'reason':'other-workstream' if d.startswith('single-query-') else 'generated/cache/vendor-or-symlink; not traversed or hashed','owner':'gpu-execution' if d.startswith('single-query-') else 'layout'})
  for name in sorted(files):
   p=Path(base)/name;s=str(p.relative_to(ROOT));rel=p.relative_to(root)
   if name.startswith('single-query-'):
    exclusions.append({'source':s,'reason':'other-workstream','owner':'gpu-execution'});continue
   if p.is_symlink():exclusions.append({'source':s,'reason':'symlink not followed','owner':'layout'});continue
   size=p.stat().st_size;digest=sha(p);suf=p.suffix
   code=suf in {'.py','.sh','.cpp','.hpp','.cu','.cuh','.h','.js'}
   ev='frozen-source' if code else 'historical-evidence'
   status='reviewed-existing-not-reaccepted';sup=[]
   deps=['DEPENDENCIES.md#blockgraph' if root.name.startswith('hbf-blockgraph') else 'DEPENDENCIES.md#layout']
   if '/latency-v' in s:deps=['DEPENDENCIES.md#latency'];ev='conditional-model-or-stage-calibration' if not code else ev
   action='keep-code' if code else 'keep-evidence';reason='Frozen experimental source; preserve original provenance even for duplicate bytes.' if code else 'Compact report/configuration/summary/audit or bounded per-query evidence; retain positive and negative findings.'
   invalid=('/initial_two_worker_incomplete/' in s or '/timing_initial_fixture_failed/' in s or name in {'INITIAL_NVRTC_FAILURE.json','gpu_nvrtc_failed.log','block_ncu_all.csv'} or (str(rel) in {'results/test_graph_bnp_L88.npz','results/test_original_L96.npz','results/test_train_paths_L80.npz'}))
   if invalid and not code:
    action='archive-invalid';status='historical-failure-not-default-result';reason='Historical failure: incomplete/failed timing fixture, NVRTC failure, no NCU counter access, or first-round held-out recall below .95; see report/ERRATA.'
    sup=['experiments/layout/'+root.name+('/latency-v2/ERRATA.md' if '/latency-v2/' in s else '/REPORT.md' if root.name.startswith('trace-') else '/results/REPORT.md')]
   raw=(suf in {'.log','.stderr','.stdout','.err','.trace','.events','.bin','.u32','.fbin','.idx','.nsys-rep','.ncu-rep','.sqlite','.so','.cubin','.a'} or name in {'replay','image_probe','sparse_probe'} or suf in {'.tgz','.gz','.zip'} or ('/latency-v2/data/' in s and suf=='.npy') or (suf in {'.npz','.npy'} and ('queries' in name or name.startswith('train_') or 'layout_' in name)))
   if size>=10*2**20 or raw:
    action='external-artifact';reason='Raw data/trace/index/profile/archive/platform binary or >=10 MiB; preserve bytes outside ordinary Git with verified hash; publication location pending.'
   if name=='preliminary.tgz':status='superseded-invalid-snapshot';reason+=' Pre-errata physical score counts; never use as final result.';sup=['experiments/layout/'+root.name+'/latency-v2/final_evidence.tgz']
   if s=='hbf-blockgraph-2026-11-24/gpu.cu':
    action='review-required';status='historical-source-hash-mismatch';reason='Current gpu.cu differs from results/sha256.json and equals gpu_tensor.cu; recover measured source before asserting reproduction.'
   row=dict(source=s,target='experiments/layout/'+s,action=action,reason=reason,evidence_type=ev,status=status,superseded_by=sup,dependencies=deps,bytes=size,sha256=digest,owner='layout')
   if action=='external-artifact':row['artifact_target']='artifacts/layout/'+s
   rows.append(row)
   if suf=='.py':
    try:ast.parse(p.read_text());checks['python_syntax'].append({'source':s,'pass':True})
    except Exception as e:checks['python_syntax'].append({'source':s,'pass':False,'error':str(e)})
   if suf=='.tgz':
    try:
     with tarfile.open(p) as t:members=[m.name for m in t if m.isfile()]
     checks['archives'].append({'source':s,'members':members,'note':'names inspected only, not extracted or accepted as matching missing dependencies'})
    except Exception as e:checks['archives'].append({'source':s,'error':str(e)})
rows.sort(key=lambda r:r['source']);by={r['source']:r for r in rows}
root=ROOT/'hbf-blockgraph-2026-11-24'
for name,expected in json.loads((root/'results/sha256.json').read_text()).items():
 p=root/name;k=str(p.relative_to(ROOT));actual=by.get(k,{}).get('sha256');checks['historical_hash_comparison'].append({'source':k,'expected':expected,'actual':actual,'status':'missing-local' if actual is None else 'match' if expected==actual else 'MISMATCH'})
for v in ['latency-v2']:
 p=ROOT/'trace-page-layout-10m-2026-12-03'/v
 for name,expected in json.loads((p/'runs/manifest.json').read_text())['hashes'].items():
  q=p/name;actual=sha(q) if q.is_file() else None
  checks['historical_hash_comparison'].append({'source':str(q.relative_to(ROOT)),'expected':expected,'actual':actual,'status':'missing-local' if actual is None else 'match' if actual==expected else 'MISMATCH'})
for fn,data in [('exclusions.json',exclusions),('checks.json',checks)]:
 (OUT/fn).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
(OUT/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
counts=collections.Counter(r['action'] for r in rows);sizes={a:sum(r['bytes'] for r in rows if r['action']==a) for a in counts}
print(json.dumps({'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'actions':dict(counts),'sizes':sizes,'syntax':collections.Counter(str(r['pass']) for r in checks['python_syntax']),'historical':collections.Counter(r['status'] for r in checks['historical_hash_comparison']),'exclusions':len(exclusions)},indent=2))
