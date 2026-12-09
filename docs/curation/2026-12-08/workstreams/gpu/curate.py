from pathlib import Path
import os,json,hashlib,re,ast,collections
BASE=Path('/Users/kexin.chu/Github/paper-manager/Ongoing-Idea')
OUT=BASE/'anns-hbf-sim/docs/curation/2026-12-08/workstreams/gpu'
prefixes=('hbf-distance-','hbf-cagra-','hbf-cutlass-','anns-distance-shapes-','hbf-gpu-strong-kernels-','hbf-gpu-endtoend-','hbf-dynamic-cagra-','hbf-persistent-','hbf-epilogue-topk-','hbf-official-topk-','hbf-shape-topk-')
roots=sorted([p for p in BASE.iterdir() if p.name.startswith(prefixes)]+list((BASE/'trace-page-layout-10m-2026-12-03').glob('single-query-*')))
skip={'.git','build','vendor','__pycache__','.cache','cache','cupy','cuda','mplcache','node_modules','.venv'}
code={'.py','.cu','.cuh','.cpp','.c','.h','.hpp','.sh','.cmake','.yaml','.yml','.toml'}
archive={'.tgz','.gz','.zip','.tar','.7z','.nsys-rep','.ncu-rep','.sqlite','.so','.o','.a','.cubin','.bin','.fbin','.f32','.u32','.i64','.faiss','.index','.npz','.strace'}
rows=[];excluded=[];refs=[];syntax=[];docs=[]
for root in roots:
 files=[]
 if root.is_file():files=[root]
 else:
  for dp,ds,fs in os.walk(root,followlinks=False):
   for d in list(ds):
    p=Path(dp)/d
    if d in skip or p.is_symlink():
     excluded.append({'source':str(p.relative_to(BASE)),'reason':'generated/build/vendor/cache directory; not hashed; no deletion' if not p.is_symlink() else 'symlink not followed','action':'exclude-generated' if not p.is_symlink() else 'review-required'});ds.remove(d)
   files.extend(Path(dp)/f for f in fs)
 for p in sorted(files):
  s=p.relative_to(BASE).as_posix();r=p.relative_to(root).as_posix() if root.is_dir() else p.name
  if p.is_symlink():
   excluded.append({'source':s,'reason':'symlink not followed','action':'review-required','link':os.readlink(p)});continue
  before=p.stat();n=before.st_size;h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  assert (before.st_size,before.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns),s
  text=''
  if p.suffix in code|{'.md','.json','.txt','.log','.sha256'} and n<4*1024*1024:
   text=p.read_text(errors='replace')
  deps=[]
  if p.suffix in code|{'.md','.json','.txt'}:
   for line_no,line in enumerate(text.splitlines(),1):
    for path in re.findall(r'/(?:home|dev/shm|tmp|usr/local|opt|mnt|data|scratch)/[^\s\x22\x27`<>;,\)\]\}]+',line):
     path=path.rstrip('.:');deps.append(path)
     refs.append({'source':s,'line':line_no,'path':path,'local_literal_exists':Path(path).exists(),'remote_state':'not contacted; literal missing locally is not proof remote missing'})
  if p.suffix=='.py':
   try:ast.parse(text,filename=s);syntax.append({'source':s,'status':'AST-pass'})
   except SyntaxError as e:syntax.append({'source':s,'status':'AST-fail','detail':str(e)})
  status='archived-evidence-not-revalidated';etype='historical-evidence';action='keep-evidence';reason='Small report, configuration, audit or bounded summary retained with original provenance.';sup=None
  if p.suffix in code or p.name in {'CMakeLists.txt','Makefile'}:
   action='keep-code';etype='frozen-source';status='source-preserved-not-executed';reason='Frozen experiment source; retain even if byte-identical to another experiment.'
  elif p.suffix=='.md':etype='report-protocol-or-static-review';docs.append(s)
  elif any(w in p.name.lower() for w in ('ncu','nsys','profile','counter','sass','source_pc','hotspot','timeline')):etype='profiler-or-diagnostic-not-ordinary-timing'
  elif '/events/' in s or '/events_' in s or any(w in p.name.lower() for w in ('event','replay','model')):etype='conditional-model-or-event-audit'
  elif any(w in p.name.lower() for w in ('timing','latency','benchmark','results','summary')):etype='recorded-result-check-own-report-boundary'
  elif any(w in p.name.lower() for w in ('gate','audit','check','pass','manifest','sha256','provenance')):etype='correctness-or-provenance-audit'
  invalid=None
  if '/initial_evidence/' in s:invalid='Superseded initial evidence includes page-alignment failure; excluded from final comparison (single-query-opt README/REPORT).'
  if 'single-query-pageflow-' in s and not r.startswith('final/') and (p.name.startswith('timing') or r.startswith('results/')):
   invalid='Initial TC did not skip empty scoring pages; timing intentionally stopped; final comparison uses final/ only (SUPERSEDED.md).';sup='experiments/gpu-execution/trace-page-layout-10m-2026-12-03/single-query-pageflow-20261207/final/'
  if 'single-query-scorepaths-' in s and r.startswith('final_common/') and p.suffix not in code:
   invalid='Superseded empty-score MMA execution; final_v3 adds uniform any_score guard and repeats gates/timing/profile (PROTOCOL.md).';sup='experiments/gpu-execution/trace-page-layout-10m-2026-12-03/single-query-scorepaths-20261207/final_v3/'
  if '/rejected_build_diagnostics/' in s:invalid='Rejected mismatched build with spills; diagnostic only, not matched performance evidence.'
  if invalid:
   status='superseded-or-invalid-not-default';reason=invalid
   if action!='keep-code':action='archive-invalid'
  if s.startswith('hbf-shape-topk-'):
   sup='experiments/gpu-execution/hbf-official-topk-2026-11-20/README.md';reason+=' Later official whole-list selection removes claimed advantage over stronger baselines; original measurements remain historical valid controls.'
  bulk=('/results/' in s and p.suffix in {'.json','.npy','.npz','.csv'}) or p.name in {'ledger.jsonl','source_pc.json'} or (p.suffix=='.jsonl' and n>100000) or (p.suffix=='.npy' and n>1024*1024)
  if n>=10*1024*1024 or p.suffix in archive or bulk:
   action='external-artifact';reason+=' Preserve externally: archive/profiler/raw trace/index/data/binary or >=10MiB; do not copy bulk raw results into Git.'
  elif p.suffix=='.pyc':action='exclude-generated';reason='Regenerable Python bytecode.';etype='generated'
  row=dict(source=s,target='experiments/gpu-execution/'+s,action=action,reason=reason,evidence_type=etype,status=status,superseded_by=sup,dependencies=sorted(set(deps)),bytes=n,sha256=h.hexdigest(),owner='gpu')
  if action=='external-artifact':row['artifact_target']='artifacts/gpu-execution/'+s;row['artifact_availability']='source-present-local; external destination proposed, not copied or published'
  rows.append(row)
assert len(rows)==len({r['source'] for r in rows})
def save(name,data):
 with (OUT/name).open('x') as f:f.write(data)
save('manifest.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
save('exclusions.json',json.dumps({'policy':'Only listed directories/symlinks skipped. No source changes or deletion. Directory contents not hashed.','entries':excluded},indent=2,ensure_ascii=False)+'\n')
save('dependency-references.json',json.dumps(refs,indent=2,ensure_ascii=False)+'\n')
save('checks.json',json.dumps({'checks':'read/hash/stat stability, unique source, Python AST only; no imports, builds or GPU execution','files':len(rows),'python':syntax},indent=2)+'\n')
counts=collections.defaultdict(lambda:[0,0]); groups=collections.defaultdict(lambda:[0,0])
for r in rows:
 counts[r['action']][0]+=1;counts[r['action']][1]+=r['bytes']
 parts=r['source'].split('/');g='/'.join(parts[:2]) if parts[0]=='trace-page-layout-10m-2026-12-03' else parts[0]
 groups[g][0]+=1;groups[g][1]+=r['bytes']
save('statistics.json',json.dumps({'actions':counts,'groups':groups,'total_files':len(rows),'total_bytes':sum(r['bytes'] for r in rows),'excluded_entries':len(excluded),'python_ast_files':len(syntax),'python_ast_failures':[r for r in syntax if r['status']!='AST-pass']},indent=2)+'\n')
print(json.dumps({'actions':counts,'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'excluded':len(excluded),'ast_failures':[r for r in syntax if r['status']!='AST-pass']},indent=2))
