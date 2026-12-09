#!/usr/bin/env python3
"""Create relative links to shared graph/codecs/nav; never copy graph bytes."""
from pathlib import Path
import os,sys,json
p=Path(sys.argv[1]).resolve()
graph=p/'indices/sift1m_r64pq32'
rows=[]
for codec in ['pq','rabitq','rabitq4','rabitq8']:
 for nav in [1,10]:
  dest=p/'variants'/f'{codec}-nav{nav}';dest.mkdir(parents=True,exist_ok=True)
  sources=[Path(str(graph)+s) for s in ['_disk.index','_disk.index.tags']]
  if codec=='pq': sources += [Path(str(graph)+s) for s in ['_pq_compressed.bin','_pq_pivots.bin']]
  else:sources += sorted((p/'codecs'/codec).glob('sift1m_r64_*'))
  navroot=p/'indices' if nav==1 else p/'nav10'
  sources += sorted(navroot.glob('sift1m_r64pq32_mem.index*'))
  links=[]
  for source in sources:
   assert source.is_file(),source
   prefix='sift1m_r64pq32' if source.name.startswith('sift1m_r64pq32') else 'sift1m_r64'
   target=dest/('index'+source.name[len(prefix):])
   if target.is_symlink():assert target.resolve()==source.resolve()
   else:
    assert not target.exists(),target
    target.symlink_to(os.path.relpath(source,dest))
   links.append({'path':str(target.relative_to(p)),'target':os.readlink(target)})
  rows.append({'codec':codec,'nav_percent':nav,'prefix':str((dest/'index').relative_to(p)),'links':links})
(p/'variants.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Created',len(rows),'linked variants, no duplicate graph storage.')
