import pathlib,os,json,hashlib,subprocess,collections,re,ast
ROOT=pathlib.Path(__file__).resolve().parents[6]
REPO=ROOT/'anns-hbf-sim'
OUT=pathlib.Path(__file__).resolve().parent
assert ROOT.name=='Ongoing-Idea'
tracked=set(subprocess.check_output(['git','-C',str(REPO),'ls-files','-z']).decode().strip('\0').split('\0'))
before=(REPO/'docs/curation/2026-12-08/git-status-before.txt').read_text().splitlines()
prior={x[3:]:x[:2] for x in before}
exclusions=[]; files=[]
for base in [REPO,ROOT/'anns-simulator-audit-2026-11-22']:
 for d,ds,fs in os.walk(base,followlinks=False):
  for n in list(ds):
   p=pathlib.Path(d)/n; rel=p.relative_to(ROOT).as_posix()
   if p.is_symlink() or n in {'.git','vendor','__pycache__','.pytest_cache','.cache'} or n.startswith('build') or (base==REPO and ((rel.startswith('anns-hbf-sim/docs/curation') or rel.startswith('anns-hbf-sim/scripts/curation')) or rel in ['anns-hbf-sim/experiments','anns-hbf-sim/artifacts','anns-hbf-sim/manifests'])):
    ds.remove(n);exclusions.append({'source':rel,'reason':'out-of-scope curation/integration output' if '/curation' in rel or n in ['experiments','artifacts','manifests'] else 'build/vendor/git/cache or symlink; not traversed or hashed','action':'exclude-generated','deleted':False})
  files += [pathlib.Path(d)/n for n in fs]
files.append(ROOT/'HBF-ANNS-Simulator_ARCH.md')
rows=[]; syntax=[]; paths=[]
code_ext={'.py','.cpp','.hpp','.h','.cu','.sh','.cfg','.ini','.inc','.yml','.yaml','.patch'}
compact=re.compile(r'(summary|report|verdict|audit|status|manifest|protocol|profile|freeze|frozen|acceptance|contract|environment|source|sha256|input|config|check|gate|paired|curve|prediction|witness|validation|result)',re.I)
for p in sorted(files):
 source=p.relative_to(ROOT).as_posix();native=source.startswith('anns-hbf-sim/');rel=p.relative_to(REPO).as_posix() if native else source
 target=rel if native else ('docs/history/'+rel if p.suffix=='.md' and p.parent==ROOT else 'experiments/core-history/'+rel)
 if p.is_symlink():
  exclusions.append({'source':source,'reason':'symlink not followed','action':'exclude-generated','deleted':False});continue
 b=p.read_bytes();size=len(b);ext=p.suffix.lower();name=p.name
 state='tracked-modified-preexisting' if prior.get(rel)==' M' and native else 'untracked-preexisting' if prior.get(rel)=='??' and native else 'tracked' if native and rel in tracked else 'ignored-or-untracked' if native else 'historical-external-source'
 dep=['DEPENDENCIES.md#cpu'] if '/src/' in source or '/tests/' in source or name in ['CMakeLists.txt','bootstrap.py'] else []
 if '/gpu/' in source:dep=['DEPENDENCIES.md#gpu']
 if 'resident-' in source or '/live-v1' in source:dep+=['DEPENDENCIES.md#resident']
 if 'haven-' in source or '3dfpim' in source:dep+=['DEPENDENCIES.md#calibration']
 action='keep-evidence';kind='archived-evidence';reason='Compact provenance, protocol, result or audit; historical evidence only, not reaccepted.'
 if ext in code_ext or name in ['CMakeLists.txt','.gitignore','requirements-faiss.txt','pins.json']:
  action='keep-code';kind='frozen-source' if '/source/' in source or 'audit-2026' in source else 'source-or-config';reason='Preserve executable source/config and provenance, including frozen duplicates.'
 elif ext=='.md' or name in ['LICENSE','NOTICE','THIRD_PARTY_NOTICES.md']:
  kind='documentation-or-license';reason='Preserve interpretation, license, acceptance boundary and negative findings.'
 elif ext in {'.pyc'} or name=='.DS_Store':
  action='exclude-generated';kind='cache';reason='Regenerable local cache; no deletion authorized.'
 elif ext in {'.log','.nsys','.ncu','.tgz','.gz','.zip','.tar','.nsys-rep','.sqlite','.cubin','.bin','.faiss','.npy','.npz','.so','.o'} or size>=10*1024**2:
  action='external-artifact';kind='raw-artifact';reason='Archive/data/index/profiler/binary or >=10 MiB; retain bytes externally with hash, do not silently discard.'
 elif ext in {'.jsonl','.input','.stdin','.stdout','.stderr','.partial'} or name.startswith('trace-') or name in {'clean','corrupt_payload','early_consume','wire_writeback','wrong_address','input'} or (ext=='.json' and not compact.search(name)):
  action='external-artifact';kind='raw-record';reason='Per-run raw trace/record retained externally; avoid copying thousands of raw results into new Git batches.'
 elif ext in {'.json','.csv','.txt','.sha256','.log','.exit','.status','.sass','.svg','.png','.build','.compile'} or name in ['SHA256SUMS','PASS','MANIFEST.sha256','done']:
  pass
 else:
  action='review-required';reason='Unrecognized file role; retain and require integration review rather than infer validity.'
 invalid=('/invalid/' in source or '/initial-invalid-test/' in source or 'incomplete-archive' in name or ('/block-pq-device-v1/' in source and name.startswith('nsys-old') and not name.startswith('nsys-old-gpupq')))
 if invalid:
  reason='Invalid/incomplete historical evidence: '+('old profiler used CPU PQ, not primary GPU-PQ comparator; use nsys-old-gpupq' if 'nsys-old' in name else 'explicit invalid/incomplete location; preserve failure, exclude from default conclusions')
  kind='invalid-evidence'
  if action!='external-artifact' and action!='keep-code':action='archive-invalid'
 status=state+'; '+('invalid-not-default' if invalid else 'reviewed-inventory-only; not-reaccepted')
 row=dict(source=source,target=target,action=action,reason=reason,evidence_type=kind,status=status,superseded_by=None,dependencies=dep,bytes=size,sha256=hashlib.sha256(b).hexdigest(),owner='core')
 if action=='external-artifact':row['artifact_target']='artifacts/core/'+source
 if 'nsys-old' in name and not 'nsys-old-gpupq' in name:row['superseded_by']=target.replace('nsys-old','nsys-old-gpupq')
 if name=='research_anns_acceptance_v1.py':row['superseded_by']='scripts/research_anns_acceptance.py'
 if p.suffix=='.py':
  try:ast.parse(b,filename=source);syntax.append({'source':source,'status':'parse-pass'})
  except Exception as e:syntax.append({'source':source,'status':'parse-fail','error':str(e)})
 if ext in {'.py','.sh','.md','.json','.txt'} and size<1024**2:
  try:
   for match in sorted(set(re.findall(r'/(?:tmp|dev/shm|home)/[^\s\"\'`<>;,(){}\[\]]+',b.decode()))):
    paths.append({'source':source,'path':match,'exists_on_local_host':pathlib.Path(match).exists(),'remote_state':'not-checked'})
  except UnicodeError:pass
 rows.append(row)
(OUT/'manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
(OUT/'exclusions.json').write_text(json.dumps(exclusions,indent=2,ensure_ascii=False)+'\n')
(OUT/'absolute-path-references.json').write_text(json.dumps(paths,indent=2,ensure_ascii=False)+'\n')
(OUT/'syntax-check.json').write_text(json.dumps(syntax,indent=2)+'\n')
counts=collections.Counter(x['action'] for x in rows);sizes=collections.Counter()
for x in rows:sizes[x['action']]+=x['bytes']
matched={x['source'].removeprefix('anns-hbf-sim/') for x in rows if x['source'].startswith('anns-hbf-sim/')}
stat={'files':len(rows),'bytes':sum(x['bytes'] for x in rows),'actions':dict(counts),'action_bytes':dict(sizes),'exclusions':len(exclusions),'syntax_files':len(syntax),'syntax_failures':[x for x in syntax if x['status']!='parse-pass'],'prior_status_entries':len(prior),'prior_status_missing_from_manifest':sorted(set(prior)-matched),'sources':{s:{'files':sum(x['source'].startswith(s) for x in rows),'bytes':sum(x['bytes'] for x in rows if x['source'].startswith(s))} for s in ['anns-hbf-sim/','anns-simulator-audit-2026-11-22/','HBF-ANNS-Simulator_ARCH.md']}}
(OUT/'stats.json').write_text(json.dumps(stat,indent=2)+'\n');print(json.dumps(stat,indent=2))
