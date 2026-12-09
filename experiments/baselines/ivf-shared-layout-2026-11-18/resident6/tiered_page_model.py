import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np,json
from legacy_simulate import simulate
r=Path('/home/kexin/ivf-shared-layout-2026-11-18/resident6');out={'scope':'Fixed contiguous six-byte codes and fixed132Braw records; eachstage cold/allready, bank256channel16,24GB/s perchannel,two slots,32credits; distinct code/raw address namespaces; no perquery relayout.','queries':{}}
def stage(addresses,recordbytes):
 masks={}
 for a in map(int,addresses):
  left=recordbytes
  while left:
   page,off=divmod(a,4096);n=min(left,4096-off);mask=((1<<((off+n+63)//64))-1)^((1<<(off//64))-1);masks[page]=masks.get(page,0)|mask;left-=n;a+=n
 requests={p:m.bit_count()*64 for p,m in masks.items()};row={'records':len(addresses),'pages':len(masks),'record_bytes':recordbytes,'useful_bytes':len(addresses)*recordbytes,'sector_bytes':sum(requests.values()),'timing':{}}
 for full in (0,1):
  for tr in (1.,2.72,12.):row['timing'][f'full{full}_tr{tr}']=simulate([requests],banks=256,channels=16,tr=tr,cbw=24000.,slots=2,full=bool(full),outstanding=32)['service_us']
 return row
for q in (2817,5097,6824,6215):
 z=np.load(r/f'tiered_q{q}_trace.npz');rows={}
 for k in z.files:
  if not k.endswith('addresses'):continue
  size=6 if 'code_addresses' in k else 132;rows[k]=stage(z[k],size);print(q,k,rows[k]['pages'],rows[k]['timing']['full1_tr2.72'],flush=True)
 out['queries'][q]=rows;(r/'tiered_page_model.json').write_text(json.dumps(out,indent=2))
