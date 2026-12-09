"""Exact selected raw-record addresses to frozen cold HBF model, remote-only."""
import socket,json
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np
from legacy_simulate import simulate
r=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');out={}
for path in sorted(r.glob('full_native_v6_*_q*.npz')):
 z=np.load(path);addresses=z['raw_addresses'];masks={};useful={}
 for a in map(int,addresses):
  left=132
  while left:
   page,off=divmod(a,4096);n=min(left,4096-off)
   mask=((1<<((off+n+63)//64))-1)^((1<<(off//64))-1)
   masks[page]=masks.get(page,0)|mask;useful[page]=useful.get(page,0)+n
   a+=n;left-=n
 requests={p:mask.bit_count()*64 for p,mask in masks.items()}
 assert sum(useful.values())==len(addresses)*132
 row={'records':len(addresses),'pages':len(requests),'useful_record_bytes':sum(useful.values()),'sector_transfer_bytes':sum(requests.values()),'full_bytes':len(requests)*4096,'timing':{}}
 for full in (False,True):
  for tr in (1.,2.72,12.):row['timing'][f'full{int(full)}_tr{tr}']=simulate([requests],banks=256,channels=16,tr=tr,cbw=24000.,slots=2,full=full,outstanding=32)
 out[path.stem]=row
(r/'full_native_v6_page_model.json').write_text(json.dumps(out,indent=2));print({k:{'pages':v['pages'],'full2.72':v['timing']['full1_tr2.72']['service_us'],'partial2.72':v['timing']['full0_tr2.72']['service_us']} for k,v in out.items()})
