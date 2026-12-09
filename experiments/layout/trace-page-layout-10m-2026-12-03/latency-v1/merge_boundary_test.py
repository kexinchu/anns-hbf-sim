"""Event-level regression for bitonic padded-network cost discontinuity."""
import struct,json,subprocess
import numpy as np
from trace_io import P
out=P/'merge_boundary';out.mkdir(exist_ok=True)
np.arange(768,dtype='u4').tofile(out/'inverse.bin')
(out/'costs.txt').write_text('S 1 1000\nS 96 1000\nM 1 1000000\nM 256 1000000\nM 512 9000000\nM 4096 10000000\nC 1 1000\nC 4096 1000\n')
rows=[]
for L in [240,241]:
 chunks=[]
 def word(x):chunks.append(struct.pack('<I',x))
 def vec(x):word(len(x));chunks.append(np.array(x,'<u4').tobytes())
 for x in [0x50474131,768,1,1,L,1,0]:word(x)
 word(1);vec([]);vec(range(16));vec(range(6));vec(range(16));word(16);chunks.append(np.arange(16,dtype='<f4').tobytes());word(0);chunks.append(np.arange(15,5,-1,dtype='<u4').tobytes());chunks.append(np.array([6,1,16,0,0,6*4096],'<f8').tobytes());f=out/f'{L}.bin';f.write_bytes(b''.join(chunks));lst=out/f'{L}.list';lst.write_text(str(f)+'\n');dest=out/f'{L}.jsonl'
 subprocess.run([str(P/'replay'),str(lst),str(out/'inverse.bin'),str(dest),'-','1','8','1',str(out/'costs.txt'),'2720000','1','4'],check=True)
 s=json.loads(dest.read_text().splitlines()[-1]);assert s['merge_service_ps']==(1000000 if L==240 else 9000000);rows.append(dict(L=L,**s))
(out/'validation.json').write_text(json.dumps(dict(pass_=True,rows=rows),indent=2));print('PASS 256/257 merge boundary')
