"""Independent dependency fixtures, separate from ANN correctness fixtures."""
import struct,json,subprocess
from pathlib import Path
import numpy as np
from trace_io import P
out=P/'timing';out.mkdir(exist_ok=False)
def trace(path,parallel):
 chunks=[]
 def word(x):chunks.append(struct.pack('<I',x))
 def vec(x):word(len(x));chunks.append(np.array(x,'<u4').tobytes())
 for x in [0x50474131,72,1,1,72,1,1]:word(x)
 for pages in ([list(range(24))] if parallel else [[p] for p in range(24)]):
  p=pages[0];word(1);vec([] if p==0 else [3*(p-1)]);vec([3*v for v in pages]);vec(pages);ids=[v*3+j for v in pages for j in range(3)];vec(ids);word(len(pages));chunks.append(np.ones(len(ids),'<f4').tobytes())
 word(0);chunks.append(np.arange(10,dtype='<u4').tobytes());chunks.append(np.array([24,1 if parallel else 24,72,48,23,98304],'<f8').tobytes());path.write_bytes(b''.join(chunks))
np.arange(72,dtype='u4').tofile(out/'inverse.bin')
(out/'cost.txt').write_text('S 1 10000000\nS 96 960000000\nM 1 100000\nM 4096 100000\nC 1 100000\nC 4096 100000\n')
rows=[]
for parallel in [False,True]:
 f=out/('parallel.bin' if parallel else 'chain.bin');trace(f,parallel);(out/'input.list').write_text(str(f)+'\n')
 for frames in [1,8]:
  for overlap in [0,1]:
   tag=f'{parallel}-{frames}-{overlap}';result=out/(tag+'.jsonl');r=subprocess.run([str(P/'replay'),str(out/'input.list'),str(out/'inverse.bin'),str(result),'-','1',str(frames),str(overlap),str(out/'cost.txt'),'2720000','1','4'],capture_output=True,text=True,timeout=90)
   assert r.returncode==0,r.stderr
   s=json.loads(result.read_text().splitlines()[-1]);rows.append(dict(parallel=parallel,frames=frames,overlap=overlap,**s))
chain=[r for r in rows if not r['parallel']];assert len(set(r['makespan_ps'] for r in chain))==1;assert all(r['overlap_ps']==0 for r in chain)
par=[r for r in rows if r['parallel'] and r['frames']==8];assert par[1]['makespan_ps']<par[0]['makespan_ps'] and par[1]['overlap_ps']>0
for r in rows:assert r['peak_frames']<=r['frames']
(out/'validation.json').write_text(json.dumps(dict(pass_=True,single_chain_no_artificial_overlap=True,parallel_read_compute_overlap_reduces_time=True,rows=rows),indent=2));print('PASS independent chain/parallel timing fixtures')
