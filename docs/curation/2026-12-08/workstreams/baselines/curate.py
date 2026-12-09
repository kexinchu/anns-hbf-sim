from pathlib import Path
import json,os,hashlib,re,ast,collections,time
ROOT=Path('/Users/kexin.chu/Github/paper-manager/Ongoing-Idea')
OUT=ROOT/'anns-hbf-sim/docs/curation/2026-12-08/workstreams/baselines'
inv=json.loads((OUT.parents[1]/'inventory.json').read_text())
EX=('anns-hbf-sim','anns-distance-shapes','anns-simulator-audit','trace-page-layout','hbf-blockgraph','hbf-related-pages','hbf-distance','hbf-cagra','hbf-cutlass','hbf-gpu-strong-kernels','hbf-gpu-endtoend','hbf-dynamic-cagra','hbf-persistent','hbf-epilogue-topk','hbf-official-topk','hbf-shape-topk')
roots=[x['source'] for x in inv['sources'] if not x['source'].startswith(EX) and not x['source'].endswith('.md')]
extra=['bigann1b-residency','dino1b-deployment','bc-oracle-bounds-2026-11-23','bc-native-closedloop-2026-11-23','bc-host-ablation-2026-11-23','bc-controller-gate-2026-11-23']
roots+= [x for x in extra if (ROOT/x).exists()]
skip={'.git','build','vendor','__pycache__','.cache','.pytest_cache','node_modules','.venv','venv','CMakeFiles','flatnav','hnswlib','faiss','upstream','third_party','third-party'}
code={'.py','.sh','.cu','.cuh','.cpp','.cc','.c','.h','.hpp','.cmake','.patch','.diff','.rs'}
config={'.toml','.yaml','.yml','.ini','.cfg'}
external={'.gz','.tgz','.zip','.tar','.7z','.bin','.fbin','.fvecs','.bvecs','.ivecs','.faiss','.index','.npy','.npz','.h5','.hdf5','.so','.a','.o','.cubin','.ptx','.nsys-rep','.ncu-rep','.sqlite','.pdf','.log','.stdout','.stderr','.nsys','.ncu'}
rows=[]; exclusions=[]; refs=[]; checks=[]; stats={}; rootfiles={}; doc_notes=[]
for top in roots:
 p=ROOT/top; files=[]
 if p.is_file():files=[p]
 else:
  for base,ds,fs in os.walk(p,followlinks=False):
   for d in list(ds):
    q=Path(base)/d
    if d in skip or q.is_symlink():
     ds.remove(d);exclusions.append({'source':str(q.relative_to(ROOT)),'action':'exclude-generated' if not q.is_symlink() else 'review-required','reason':'build/vendor/cache/git excluded from recursive hashing; no deletion; check unique source provenance before migration' if not q.is_symlink() else 'symlink not followed','link_target':os.readlink(q) if q.is_symlink() else None})
   for f in fs:
    q=Path(base)/f
    if q.is_symlink():exclusions.append({'source':str(q.relative_to(ROOT)),'action':'review-required','reason':'symlink not followed','link_target':os.readlink(q)})
    elif q.is_file():files.append(q)
 rootfiles[top]=sorted(files)
from concurrent.futures import ThreadPoolExecutor
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return p,h.hexdigest()
allfiles=[p for fs in rootfiles.values() for p in fs]
print('HASHING',len(allfiles),flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
 hashes=dict(pool.map(digest,allfiles))
print('HASHING COMPLETE',flush=True)
for top,files in rootfiles.items():
 print("HASH",top,len(files),flush=True)
 docs=[p for p in files if p.suffix=='.md']
 doc_notes.append({'source':top,'documents':[str(p.relative_to(ROOT)) for p in docs]})
 for p in files:
  rel=str(p.relative_to(ROOT)); ext=p.suffix.lower(); size=p.stat().st_size
  iscode=ext in code or p.name in ('CMakeLists.txt','Makefile')
  isdoc=ext=='.md' or 'LICENSE' in p.name or 'COPYING' in p.name
  semantic=bool(re.search(r'(summary|aggregate|manifest|protocol|contract|verdict|audit|identity|sha256|status|environment|final.*result|findings|quality|allocation|budget|metadata|config|invalid|failure|frozen)',p.name,re.I))
  deps=[]; txt=''
  if (iscode or isdoc) and size<2*1024*1024:
   try:txt=p.read_text(errors='replace')
   except OSError:pass
  if iscode or isdoc:
   for i,line in enumerate(txt.splitlines(),1):
    for m in re.finditer(r'/(?:dev/shm|tmp|home|mnt|data|opt|Users)/[^\s\x60\x22\x27<>;,\)\]}]+',line):
     dep=m.group().rstrip('.:'); deps.append(dep)
     refs.append({'source':rel,'line':i,'path':dep,'local_exists':(dep.startswith(str(ROOT)+'/') and Path(dep).exists()),'status':'local-present' if (dep.startswith(str(ROOT)+'/') and Path(dep).exists()) else 'not-present-at-local-path; remote existence unverified'})
  if ext=='.py':
   try:ast.parse(txt or p.read_text(errors='replace'),filename=rel); checks.append({'source':rel,'check':'ast.parse','status':'pass'})
   except Exception as e:checks.append({'source':rel,'check':'ast.parse','status':'fail','detail':str(e)})
  action='keep-evidence'; et='historical-compact-evidence'; reason='Preserve compact historical evidence; no new runtime acceptance'
  if iscode or ext in config:action='keep-code';et='frozen-source-or-config';reason='Preserve experiment-specific frozen implementation and provenance, including duplicate source'
  elif isdoc:et='report-protocol-or-license';reason='Preserve interpretation, protocol, negative results and licensing boundaries'
  elif ext in external or size>=10*1024*1024:
   action='external-artifact';et='raw-data-binary-archive-or-profile';reason='External immutable artifact; retain hash/location; not ordinary Git input'
  elif ext in {'.pyc','.DS_Store'} or p.name=='.DS_Store':action='exclude-generated';et='generated-cache';reason='Regenerable cache or OS metadata; no deletion'
  elif not semantic and (len(files)>100 or size>256*1024) and ext not in config:
   action='external-artifact';et='raw-run-or-diagnostic-artifact';reason='Keep raw per-run evidence externally instead of copying bulk result collections into Git'
  if not iscode and not isdoc and re.search(r'(^|/)(invalid|invalid[-_][^/]*|failed[-_][^/]*)(/|$)',rel,re.I):
   if action!='external-artifact':action='archive-invalid'
   et='invalid-or-failed-historical-evidence';reason+='; invalid/failed run namespace, excluded from default performance results'
  if size>=10*1024*1024:action='external-artifact';reason='At least 10 MiB: external artifact required, retained without deletion'
  status='historical-evidence-reviewed-not-rerun'
  if action=='external-artifact':status='local-hash-verified; artifact-publication-pending; not-rerun'
  if action=='archive-invalid':status='invalid-for-default-results; retained-not-rerun'
  if top=='dino1b-deployment':status+='; incomplete-deployment-screen'
  if top=='bigann1b-residency':status+='; incomplete-residency-frontier'
  row=dict(source=rel,target='experiments/baselines/'+rel,action=action,reason=reason,evidence_type=et,status=status,superseded_by=None,dependencies=sorted(set(deps)),bytes=size,sha256=hashes[p],owner='baselines')
  if action=='external-artifact':row['artifact_target']='artifacts/baselines/'+rel
  if top.startswith('gpu-rabitq-feedback') and p.name=='RESULTS.md':row['superseded_by']='experiments/baselines/gpu-rabitq-causal-2026-11-19/RESULTS.md';row['reason']+='; causal follow-up corrects interpretation, preserves original measurement'
  rows.append(row)
for top in roots:
 rs=[r for r in rows if r['source']==top or r['source'].startswith(top+'/')]
 stats[top]={'files':len(rs),'bytes':sum(r['bytes'] for r in rs),'actions':dict(collections.Counter(r['action'] for r in rs))}
(OUT/'manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in sorted(rows,key=lambda x:x['source'])))
(OUT/'exclusions.json').write_text(json.dumps({'scope_excluded_prefixes':EX,'top_level_markdown':'integration owner','entries':exclusions},ensure_ascii=False,indent=2)+'\n')
(OUT/'dependency-references.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in refs))
(OUT/'static-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
(OUT/'counts.json').write_text(json.dumps({'roots':stats,'total_files':len(rows),'total_bytes':sum(r['bytes'] for r in rows),'actions':{a:{'files':sum(r['action']==a for r in rows),'bytes':sum(r['bytes'] for r in rows if r['action']==a)} for a in sorted(set(r['action'] for r in rows))}},indent=2)+'\n')
(OUT/'document-index.json').write_text(json.dumps(doc_notes,indent=2)+'\n')
print(json.dumps({'roots':len(roots),'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'actions':dict(collections.Counter(r['action'] for r in rows)),'excluded_subtrees':len(exclusions),'ast_checks':len(checks),'ast_failures':[x for x in checks if x['status']=='fail'],'references':len(refs)},indent=2))
