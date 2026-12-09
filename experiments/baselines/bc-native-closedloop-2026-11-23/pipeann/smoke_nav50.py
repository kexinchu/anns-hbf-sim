from pathlib import Path
import subprocess,os,json,struct
import numpy as np
r=Path('/home/kec23008/bc-native-closedloop-20261123');p=r/'pipeann';d=p/'nav50-smoke';d.mkdir(exist_ok=True)
subprocess.run(['python3',str(p/'create_nav50_variants.py'),str(p),str(p/'nav50')],check=True)
e=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PIPEANN_SCRATCH_THREADS='1',BC_SQPOLL_POLICY='off',BC_WARMUP_FILE=str(p/'correctness/off_warmup.fbin'),PIPEANN_TRACE_LIMIT='2',PIPEANN_OUTPUT=str(d/'native'))
c=['taskset','-c','16',str(p/'instrumented-cqe-guard/build-static/tests/search_disk_index'),'float',str(p/'variants/pq-nav50/index'),'1','8',str(p/'correctness/off_query.fbin'),'null','10','l2','pq','2','10','100']
with (d/'native.log').open('w') as f:subprocess.run(c,env=e,stdout=f,stderr=subprocess.STDOUT,check=True)
def fb(f):
 with f.open('rb') as h:n,d=struct.unpack('<II',h.read(8))
 return np.memmap(f,dtype='<f4',mode='r',offset=8,shape=(n,d))
x=fb(r/'data/base.fbin');q=fb(p/'correctness/off_query.fbin');rows=[json.loads(l) for l in (d/'native.L100.jsonl').read_text().splitlines()];assert len(rows)==2
for i,row in enumerate(rows):
 assert len(set(row['ids']))==10 and row['request_count']==row['completed_observed'] and row['requested_bytes']==row['completed_bytes']
 assert np.array_equal(np.sum((x[row['ids']].astype('f8')-q[i].astype('f8'))**2,axis=1),np.asarray(row['distances']))
z={'queries':2,'max_fp64_distance_error':0,'command':c,'scope':'02 CPU/HDD nav50 native PQ path correctness only, 2 warmup. Not recall tuning or performance. No01 query.'}
(d/'NAV50_SMOKE.json').write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))
