"""Independent CPU-only audit. Execute exclusively on kexin-server."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, hashlib, json, socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args()
d=Path(a.directory);root=d.parent.parent
r=json.loads((d/'results.json').read_text());assert r['complete'] and len(r['rows'])==6
assert {(x['qid'],x['repeat']) for x in r['rows']}=={(q,t) for q in (1793,111) for t in range(3)}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
for name,h in r['config']['source_hashes'].items():assert digest(root/name)==h
manifest_path=root/'resident8/ordinary_entrypoint_performance_membership.json'
assert digest(manifest_path)==r['config']['manifest_sha256']
membership=json.loads(manifest_path.read_text())
layout=np.load('/data/bigann1b-gate/imi-layout.npz');counts=layout['counts'];offsets=layout['offsets']
seen=[]
for q in (1793,111):
 for tag in ('startup','pass0','pass1','pass2'):
  f=d/f'q{q}_{tag}.npz';z=np.load(f)
  cells=z['cells'].astype('i8');ends=z['ends'].astype('i8');pos=z['positions'].astype('i8')
  assert len(cells)==len(np.unique(cells))==317
  assert np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])])
  assert len(pos)==len(np.unique(pos))==20000 and pos.min()>=0 and pos.max()<ends[-1]
  ordered=np.sort(pos);assert np.array_equal(z['record_positions'],ordered)
  frozen=membership['references'][str(q)]
  assert digest(frozen['npz_path'])==frozen['npz_sha256']
  original=np.load(frozen['npz_path'])
  assert np.array_equal(ordered,np.sort(original['positions']))
  assert np.array_equal(cells,original['cells']) and np.array_equal(ends,original['ends'])
  slot=np.searchsorted(ends[1:],ordered,side='right');c=cells[slot];local=ordered-ends[slot]
  assert np.all(local>=0) and np.all(local<counts[c])
  physical=offsets[c].astype('i8')*4096+local*132
  address=((c%2)<<50)+physical
  assert np.all(address%4==0)
  assert np.all(physical+132<=offsets[c]*4096+counts[c]*132)
  sectors=z['sector_addresses'];pages=z['pages'];masks=z['masks'];csr=z['sector_offsets']
  refs=z['record_sector_indices'];bo=z['record_byte_offsets']
  # Independent explicit interval division: inclusive last byte determines sectors.
  required=set();pm={}
  for addr in address:
   for sec in range(int(addr)//64,(int(addr)+131)//64+1):
    required.add(sec*64);page=sec//64;pm[page]=pm.get(page,0)|(1<<(sec%64))
  assert len(sectors)==len(np.unique(sectors)) and set(map(int,sectors))==required
  assert len(pages)==len(np.unique(pages))==len(pm)
  assert {int(k):int(v) for k,v in zip(pages,masks)}==pm
  assert len(csr)==len(pages)+1 and int(csr[0])==0 and int(csr[-1])==len(sectors)
  assert np.all(csr[1:]>=csr[:-1])
  for i,(page,mask) in enumerate(zip(pages,masks)):
   expect=[int(page)*4096+64*j for j in range(64) if int(mask)&(1<<j)]
   assert list(map(int,sectors[int(csr[i]):int(csr[i+1])]))==expect
  assert refs.shape==(20000,3) and np.all(refs<len(sectors)) and np.array_equal(bo,address%64)
  resolved=sectors[refs]
  assert np.array_equal(resolved[:,0]+bo,address)
  assert np.all(resolved[:,1]==resolved[:,0]+64) and np.all(resolved[:,2]==resolved[:,1]+64)
  assert np.all(bo.astype('i8')+132<=192)
  assert np.all((resolved[:,0]>>50)==(c%2)) and np.all((resolved[:,2]>>50)==(c%2))
  seen.append(dict(qid=q,tag=tag,pages=len(pages),sectors=len(sectors),crossing_records=int(np.sum(address//4096!=(address+131)//4096)),npz_sha256=digest(f)))
assert r['frontend_memory']['persistent_device_bytes']==81*20000+1296
assert r['frontend_memory']['selected_positions_protected']
out=dict(complete=True,cpu_only=True,source_sha256=digest(__file__),result_sha256=digest(d/'results.json'),artifacts=seen,checks='actual arrays, positions, extents, file namespace, page masks, unique sectors, CSR and every 132-byte assembly interval',scope='two existing queries only; no receiver/controller/raw-refine or HBF hardware validation')
target=d/'independent_baselines_audit.json';assert not target.exists();target.write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
