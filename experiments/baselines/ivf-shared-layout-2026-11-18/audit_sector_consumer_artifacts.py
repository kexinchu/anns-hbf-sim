"""Independent direct-record CPU audit, remote only; no CUDA import."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse, hashlib,json,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();d=Path(a.directory);root=d.parent.parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.loads((d/'results.json').read_text());assert r['complete'] and len(r['rows'])==6
desc=json.loads((d/'independent_baselines_audit.json').read_text());assert desc['complete'] and desc['result_sha256']==digest(d/'results.json')
complete=json.loads((root/'resident8/full_pq8x8_complete.json').read_text())
layout=np.load('/data/bigann1b-gate/imi-layout.npz');offsets=layout['offsets']
raw=[np.memmap(s['path'],'u1','r') for s in complete['sources']];rows=[]
for q in (1793,111):
 with open('/data/bigann1b-gate/query.bin','rb') as f:
  f.seek(8+q*128);query=np.fromfile(f,'u1',128).astype('i4')
 z=np.load(d/f'q{q}_startup.npz');pos=z['record_positions'].astype('i8');cells=z['cells'].astype('i8');ends=z['ends']
 slot=np.searchsorted(ends[1:],pos,side='right');c=cells[slot]
 address=offsets[c].astype('i8')*4096+(pos-ends[slot])*132
 records=np.empty((len(pos),132),'u1')
 for disk in (0,1):
  keep=c%2==disk;records[keep]=raw[disk][address[keep,None]+np.arange(132)]
 ids=records[:,:4].copy().view('<u4').ravel();distance=np.sum((records[:,4:].astype('i8')-query)**2,axis=1)
 assert len(np.unique(ids))==20000 and np.all(ids<1000000000)
 keys=(distance.astype('u8')<<np.uint64(32))|ids.astype('u8');top=np.lexsort((ids,distance))[:10]
 for tag in ('startup','pass0','pass1','pass2'):
  f=d/f'q{q}_{tag}_raw.npz';got=np.load(f)
  assert np.array_equal(got['keys'],keys)
  assert np.array_equal(got['top10_keys'],keys[top])
  assert np.array_equal(got['top10_original_ids'],ids[top])
  assert np.array_equal(got['top10_squared_l2'],distance[top])
  rows.append(dict(qid=q,tag=tag,all_candidate_keys_exact=True,original_id_tie_top10_exact=True,npz_sha256=digest(f)))
m=r['consumer_memory'];assert m['sector_payload_bytes']==192*20000 and m['compound_key_bytes']==8*20000 and m['retained_index_bytes']==4*20000 and m['consumer_output_bytes']==96
assert m['actual_raw_staging_bytes']==204*20000 and m['compact_buffer_replaced']
assert r['producer_memory']['raw_staging_bytes']==204*20000
labels=[x['label'] for x in r['ledger']]
assert labels.index('sector_payload192R_replaces_compact132R_before_arena')<labels.index('ordinary_persistent_arena')
assert r['config']['physical_rx_fifo_bytes_allocated']==0
for name,h in r['config']['source_hashes'].items():assert digest(root/name)==h
out=dict(complete=True,cpu_only=True,source_sha256=digest(__file__),result_sha256=digest(d/'results.json'),raw_outputs=rows,memory=m,scope='direct complete132B CPU record oracle matches all20000 GPU keys and exact top10 for two existing queries; fixture only, no physical ingress or E2E')
target=d/'independent_raw_consumer_audit.json';assert not target.exists();target.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
