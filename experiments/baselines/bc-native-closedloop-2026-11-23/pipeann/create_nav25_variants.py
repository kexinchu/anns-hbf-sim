from pathlib import Path
import os,json,sys
p=Path(sys.argv[1]);nav=Path(sys.argv[2]);graph=p/'indices/sift1m_r64pq32';rows=[]
for codec in ['pq','rabitq4','rabitq8']:
 d=p/'variants'/f'{codec}-nav25';d.mkdir(parents=True,exist_ok=True)
 files=[Path(str(graph)+x) for x in ['_disk.index','_disk.index.tags']]
 files+=([Path(str(graph)+x) for x in ['_pq_compressed.bin','_pq_pivots.bin']] if codec=='pq' else sorted((p/'codecs'/codec).glob('sift1m_r64_*')))
 files+=sorted(nav.glob('sift1m_r64pq32_mem.index*'))
 for src in files:
  assert src.is_file(),src
  pre='sift1m_r64pq32' if src.name.startswith('sift1m_r64pq32') else 'sift1m_r64'
  dst=d/('index'+src.name[len(pre):]);target=os.path.relpath(src,d)
  if dst.is_symlink():assert dst.resolve()==src.resolve()
  else:assert not dst.exists();dst.symlink_to(target)
  rows.append({'path':str(dst),'target':target})
(p/'NAV25_VARIANTS.json').write_text(json.dumps(rows,indent=2)+'\n');print('nav25 variants',len(rows))
