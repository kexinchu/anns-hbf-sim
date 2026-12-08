from pathlib import Path
import json,re,collections
out=Path(__file__).resolve().parent;root=out.parents[5]
rows=[json.loads(l) for l in (out/'manifest.jsonl').read_text().splitlines()]
rootcounts=collections.Counter(r['source'].split('/')[0] for r in rows)
for r in rows:
 p=Path(r['source']); name=p.name.lower()
 if r['action']=='keep-evidence' and rootcounts[p.parts[0]]>500 and len(p.parts)>=4 and p.suffix!='.md':
  r.update(action='external-artifact',evidence_type='bulk-per-run-evidence',reason='Bulk expanded per-run/configuration output; preserve externally, retain overall reports and audits in Git',artifact_target='artifacts/baselines/'+r['source'])
 if name.startswith('invalid_query_offset_') and p.suffix=='.json':
  r.update(action='archive-invalid',evidence_type='invalid-query-cohort-ranking',status='invalid-for-default-results; historical-not-rerun',reason='Slice-local IDs were interpreted as absolute; included calibration4096:4608 and omitted512:1024. See evidence/INVALID_query_offset_NOTE.md',superseded_by='experiments/baselines/hbf-nav-residency-2026-12-03/evidence/training_rankings_corrected.json')
 if r['action']=='keep-evidence' and re.search(r'(nvidia|gpu[-_]monitor|supervisor|iostat|cpuinfo|gpu[-_]status|machine[-_]log)',name):
  r.update(action='external-artifact',evidence_type='machine-log',reason='Machine diagnostic log: excluded from direct Git by CONTRIBUTING, retained externally',artifact_target='artifacts/baselines/'+r['source'])
 if r['action']=='keep-evidence' and p.suffix=='':
  with (root/p).open('rb') as f:magic=f.read(4)
  if magic in (b'\x7fELF',b'\xcf\xfa\xed\xfe',b'\xfe\xed\xfa\xcf',b'\xca\xfe\xba\xbe'):
   r.update(action='external-artifact',evidence_type='compiled-binary',reason='Executable binary detected by file magic; not direct Git',artifact_target='artifacts/baselines/'+r['source'])
 if '/pipeann/inspect/src/' in r['source']:
  r.update(action='review-required',reason='Extracted third-party source for inspection; confirm license/provenance and prefer upstream pin/patch before direct Git',status='third-party-source-review-required')
 if r['source'].startswith('hbf-abc-experiment-design-2026-11-24/execution/shared/native-formal-v1/P3-quality4096/') and name=='timeline.jsonl':
  r.update(action='keep-evidence',reason='Necessary small timeline input for existing dependency-validation clock audit',evidence_type='required-audit-input');r.pop('artifact_target',None)
 r['reproducibility']='historical-evidence-only' if r['action'] not in ('keep-code',) else 'source-present; runtime-requires-dependency-resolution'
 if r['source'].startswith('dino1b-deployment/'):r['reproducibility']='historical-incomplete-screen-only'
acts={a:{'files':sum(r['action']==a for r in rows),'bytes':sum(r['bytes'] for r in rows if r['action']==a)} for a in sorted({r['action'] for r in rows})}
roots={}
for r in rows:
 t=r['source'].split('/')[0];v=roots.setdefault(t,{'files':0,'bytes':0});v['files']+=1;v['bytes']+=r['bytes']
(out/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
(out/'counts.json').write_text(json.dumps(dict(total_files=len(rows),total_bytes=sum(r['bytes'] for r in rows),actions=acts,roots=roots),indent=2)+'\n')
checks=json.loads((out/'static-checks.json').read_text()); failures=[r for r in checks if r['status']!='pass']
report=(out/'summary_body.md').read_text()+'\n## 文件级统计\n\n'
report+=f"共 {len(roots)} 个顶层来源、{len(rows):,} 个文件，{sum(r['bytes'] for r in rows):,} bytes（{sum(r['bytes'] for r in rows)/1024**3:.3f} GiB）。扩展来源含BIGANN、DINO与bc四目录；不与原inventory初筛数量直接等同。\n\n| action | 文件数 | bytes |\n|---|---:|---:|\n"
for a,v in acts.items():report+=f"| {a} | {v['files']:,} | {v['bytes']:,} |\n"
report+=f"\nPython AST检查 {len(checks)} 个文件，{len(failures)} 个失败；只检查语法，不运行源码。\n"
for f in failures:report+=f"- `{f['source']}`：{f.get('detail','')}\n"
report+='\n各来源：\n\n| 来源 | 文件数 | bytes |\n|---|---:|---:|\n'
for t,v in roots.items():report+=f"| {t} | {v['files']} | {v['bytes']} |\n"
(out/'SUMMARY.md').write_text(report)
print(json.dumps({'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'actions':acts,'ast_failures':failures},indent=2))
