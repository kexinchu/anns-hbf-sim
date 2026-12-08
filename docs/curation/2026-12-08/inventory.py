"""Read-only candidate inventory; no migration, deletion or Git staging."""
import os,json,collections,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[4];out=Path(__file__).resolve().parent
keys=('hbf','anns','cagra','starling','margo','layout','prefetch','rabitq')
skip={'.git','__pycache__','vendor','node_modules','.venv','build','build-upstream'}
rows=[];large=[]
for p in sorted(root.iterdir()):
 if not any(k in p.name.lower() for k in keys):continue
 files=[];omitted=[];links=[]
 if p.is_file():files=[p]
 elif p.is_dir():
  for d,ds,fs in os.walk(p,followlinks=False):
   for n in ds[:]:
    if n in skip or n.startswith('build-') or (Path(d)/n).is_symlink():
     omitted.append(str((Path(d)/n).relative_to(root)));ds.remove(n)
   for n in fs:
    f=Path(d)/n
    if f.is_symlink():links.append(str(f.relative_to(root)))
    else:files.append(f)
 sizes=[];reports=[];ext=collections.Counter()
 for f in files:
  try:s=f.stat().st_size
  except FileNotFoundError:continue
  sizes.append(s);ext[f.suffix or '[none]']+=1
  if s>=50*1024*1024:large.append({'path':str(f.relative_to(root)),'bytes':s})
  if f.suffix=='.md' and any(k in f.name.lower() for k in ('report','readme','protocol','result','status','finding','accept','review')):reports.append(str(f.relative_to(root)))
 rows.append({'source':p.name,'files':len(sizes),'bytes':sum(sizes),'extensions':dict(ext),'reports':reports,'excluded_dirs':omitted,'symlinks':links,'classification':'core-existing' if p.name=='anns-hbf-sim' else ('direct-hbf' if 'hbf' in p.name.lower() else 'related-review-required')})
(out/'inventory.json').write_text(json.dumps({'scope':'name-based candidates in Ongoing-Idea; build/vendor/git/cache excluded; symlinks not followed; relevance not yet approved','sources':rows,'large_files':sorted(large,key=lambda x:-x['bytes'])},indent=2))
lines=['# 本地候选目录清单（初筛）','','不代表逐文件保留决定。逻辑大小；排除 build/vendor/.git/cache，不跟随符号链接。','','| 来源 | 文件数 | MiB | 报告数 | 初筛类别 |','|---|---:|---:|---:|---|']
for r in rows:lines.append(f"| `{r['source']}` | {r['files']} | {r['bytes']/2**20:.2f} | {len(r['reports'])} | {r['classification']} |")
(out/'INVENTORY.md').write_text('\n'.join(lines)+'\n')
print('sources',len(rows),'files',sum(r['files'] for r in rows),'GiB',sum(r['bytes'] for r in rows)/2**30,'large>=50MiB',len(large))
for r in sorted(rows,key=lambda x:-x['bytes'])[:12]:print(r['source'],r['files'],round(r['bytes']/2**20,1),'MiB')
