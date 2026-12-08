"""CPU reproduction of installed CUTLASS SIMT A shared-address mapping; no GPU."""
import json,hashlib
from pathlib import Path

def inspect(bm,bn,wm,wn,bk=8):
 threads=(bm//wm)*(bn//wn)*32;pad=32//bk;stride=bm+pad;iterations=(bm+(threads//bk)-1)//(threads//bk)
 writes={};outside=[]
 for t in range(threads):
  for j in range(iterations):
   m=t//bk+j*(threads//bk);k=t%bk;addr=m+k*stride
   writes.setdefault(addr,[]).append(dict(thread=t,m=m,k=k,valid=m<bm))
   if m>=bm:outside.append(dict(thread=t,m=m,k=k,address=addr))
 collisions=[dict(address=a,writes=w) for a,w in writes.items() if len(w)>1]
 return dict(shape=[bm,bn,bk],warp=[wm,wn,bk],threads=threads,shared_A_column_stride=stride,threadmap_iterations=iterations,outside_logical_A_rows=len(outside),collision_addresses=len(collisions),example_collisions=collisions[:4])
rows=[inspect(8,128,8,32),inspect(4,128,4,32),inspect(8,128,8,64),inspect(4,128,4,128),inspect(16,128,8,64)]
assert rows[0]['collision_addresses'] and rows[1]['collision_addresses']
assert all(not r['collision_addresses'] and not r['outside_logical_A_rows'] for r in rows[2:])
p=Path(__file__);out=dict(method='Exact integer reproduction of PitchLinearStripminedThreadMap initial_offset, Simt transpose and column-major shared_A layout. Actual default threadmap iterations used. Does not run CUDA.',script_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=rows)
p.with_suffix('.json').write_text(json.dumps(out,indent=2));print(json.dumps(rows,indent=2))
