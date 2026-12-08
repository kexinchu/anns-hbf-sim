from pathlib import Path
import os,json,hashlib,re,collections,ast,tarfile
ROOT=Path(__file__).resolve().parents[6]
OUT=Path(__file__).resolve().parent
assert ROOT.name=='Ongoing-Idea',ROOT
rows=[]; exclusions=[]; checks=[]; refs=[];archives=[]
code={'.py','.cpp','.cu','.cuh','.h','.hpp','.sh','.cfg','.inc','.diff'}
invalid_rules={'serial-selection-diagnostic':'v16 serial selector stopped; final parallel selector supersedes timings','serial-centroid-diagnostic':'v5 serial centroid implementation replaced; excluded from final timings','dma-notification-diagnostic':'v17 preliminary DMA notification replaced by mapped notification','unexecuted-draft':'uncompiled/unexecuted draft; no experimental evidence','initial-radix':'v10 initial radix regresses small inputs; final scale-dependent merge replaces it','quality-beam128.json':'v23 recall 94.375% fails 95% gate; replaced by shared beam256 quality point'}
for top in sorted(ROOT.glob('hbf-related-pages-a6000-*')):
 if not any(top.iterdir()):exclusions.append({'source':top.name,'kind':'empty-directory','reason':'verified empty; no file row invented'})
 for cur,dirs,files in os.walk(top,followlinks=False):
  for d in list(dirs):
   if d in {'build','vendor','.git','__pycache__','.cache','cache'}:
    p=Path(cur)/d;exclusions.append({'source':str(p.relative_to(ROOT)),'kind':'generated-directory','reason':'build/vendor/git/cache excluded without per-file hashing'});dirs.remove(d)
  for name in sorted(files):
   p=Path(cur)/name;s=str(p.relative_to(ROOT));rel=p.relative_to(top);size=p.lstat().st_size
   if p.is_symlink():
    exclusions.append({'source':s,'kind':'symlink','link_target':os.readlink(p),'target_exists_locally':p.exists(),'reason':'not followed or dereferenced; integration must repair original dependency'});continue
   h=hashlib.sha256()
   with p.open('rb') as f:
    while chunk:=f.read(8*1024*1024):h.update(chunk)
   low=s.lower();bad=next((v for k,v in invalid_rules.items() if k in s),None)
   status='historical-evidence-reviewed-not-rerun';sup=[]
   if 'graphnext-v6' in s:
    status='superseded-serialized-timing';sup=['hbf-related-pages-a6000-2026-12-04/concurrent-v7/RESULTS.md']
   if bad:status='excluded-from-default-results'
   if 'node-frontier-v22' in s:status='offline-predictor-or-baseline-only-no-new-policy-speedup'
   if 'tree-bound-replay' in s:status='conditional-fixed-decision-replay-not-universal-bound'
   if 'v1/' in s:status='superseded-synchronization-heavy-pilot';sup=['hbf-related-pages-a6000-2026-12-03/RESULTS.md']
   if 'quality-beam128' in s:sup=['hbf-related-pages-a6000-2026-12-03/fused-top8-v23/quality-beam256.json']
   binary=p.suffix in {'.so','.o','.f32','.u32','.bin','.npy','.npz','.joblib','.tgz','.gz','.nsys-rep','.sqlite','.ncu-rep'}
   with p.open('rb') as f:magic=f.read(4)
   binary=binary or magic==b'\x7fELF'
   raw= p.suffix=='.jsonl' and (size>1024*1024 or any(x in low for x in ['ledger','waves','trace','warm','guard','ablation','lifetime']))
   raw=raw or (p.suffix=='.json' and size>1024*1024 and any(x in low for x in ['trace','paths','records','lifetime']))
   if size>=10*1024*1024 or binary or raw or p.suffix in {'.log','.stderr','.stdout'}:
    action='external-artifact';etype='raw-or-binary-artifact';reason='Preserve original bytes outside ordinary Git; large/raw trace, frozen binary, data, model or archive.'
   elif p.suffix in code or any(x in name for x in ['.cu.','.cuh.']):
    action='keep-code';etype='frozen-source-or-configuration';reason='Preserve experiment-specific frozen source/configuration and provenance even when duplicated.'
   elif bad or ('graphnext-v6' in s and p.suffix not in {'.md'}):
    action='archive-invalid';etype='historical-diagnostic';reason=bad or 'v6 timing serialized per group; use v7 for concurrent performance; retain functional audit separately.'
   elif size==0 or (p.suffix=='.log' and not any(x in name.lower() for x in ['fail','error','audit','check','build','accept','negative'])):
    action='exclude-generated';etype='regenerable-log-or-marker';reason='Routine log/empty completion marker; retained in source, not a primary Git evidence candidate.'
   else:
    action='keep-evidence';etype='protocol-report-or-compact-audit';reason='Preserve report/protocol, provenance, compact aggregate or necessary small audit/per-query evidence.'
   if bad:reason+=' '+bad
   deps=[]
   if p.suffix in code or p.suffix=='.md':
    txt=p.read_text(errors='replace')
    found=sorted(set(re.findall(r'/(?:dev/shm|tmp|home|usr/local)/[^\s\x00\"\'`;,()<>]+',txt)))
    deps=found
    if found:refs.append({'source':s,'references':found})
    if p.suffix=='.py':
     try:ast.parse(txt);checks.append({'source':s,'check':'ast.parse','ok':True})
     except SyntaxError as e:checks.append({'source':s,'check':'ast.parse','ok':False,'error':str(e)})
   if not deps and any(x in s for x in ['v9','v10','v11','v12','v13','v14','v15','v16','v17','v18','v20','v22','v23','tree-bound']):deps=['See DEPENDENCIES.md: frozen HBXim/backend, CUDA/Faiss and dataset identity']
   row=dict(source=s,target='experiments/prefetch/'+s,action=action,reason=reason,evidence_type=etype,status=status,superseded_by=sup,dependencies=deps,bytes=size,sha256=h.hexdigest(),owner='prefetch')
   if action=='external-artifact':row['artifact_target']='artifacts/prefetch/'+s
   rows.append(row)
   if p.name.endswith(('.tgz','.tar.gz')):
    try:
     with tarfile.open(p,'r|gz') as tf:
      members=[{'name':m.name,'bytes':m.size,'type':'file' if m.isfile() else 'other'} for m in tf]
     archives.append({'source':s,'members':members,'note':'headers inspected only; no extraction or per-member hash; physical archive itself hashed in manifest'})
    except Exception as e:archives.append({'source':s,'error':str(e)})
for name,obj in [('exclusions.json',exclusions),('static-checks.json',checks),('dependency-references.json',refs),('archive-members.json',archives)]:
 with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
with (OUT/'manifest.jsonl').open('x') as f:
 for row in sorted(rows,key=lambda r:r['source']):f.write(json.dumps(row,ensure_ascii=False)+'\n')
stats={a:{'files':sum(r['action']==a for r in rows),'bytes':sum(r['bytes'] for r in rows if r['action']==a)} for a in sorted(set(r['action'] for r in rows))}
with (OUT/'statistics.json').open('x') as f:json.dump({'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'actions':stats,'exclusions':len(exclusions),'python_ast_checked':len(checks),'python_ast_failures':sum(not c['ok'] for c in checks)},f,indent=2)
print(json.dumps(stats));print('files',len(rows),'python failures',[x for x in checks if not x['ok']])
