from pathlib import Path
import hashlib,json,subprocess,datetime
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');R=Path('/home/kec23008/trace-page-layout-10m-2026-12-03')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=list(P.glob('*.py'))+list(P.glob('*.cpp'))+list(P.glob('*.cu'))+list(P.glob('*.cubin'))+[P/'replay',V/'data/frozen.json',V/'data/graph_bnp.inv',V/'data/train_paths.inv',R/'inputs.json']
files += [V/'kernels.cubin',V/'trace_engine.cpp',V/'data/gt_test8.npy',R/'followup/queries.npy',R/'layout_graph_bnp.npz',R/'layout_train_paths.npz']
files += list(P.glob('cost*.txt'))+[P/'CONTRACT.md',Path('/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a'),Path('/tmp/anns-cagra-closure-20261202/build/libanns_hbm.a')]
files += [V/'data/test'/f'{m}_w16'/f'{q:04}.bin' for m in ['A','Ac','B','C'] for q in range(2)]
r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p):sha(p) for p in files},frozen_queries=json.loads((V/'data/frozen.json').read_text()),inputs=json.loads((R/'inputs.json').read_text()),conditional_HBF=True,single_query=True)
for name,cmd in [('gpu',['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv']),('cpu',['lscpu']),('memory',['free','-b']),('load',['uptime'])]:r[name]=subprocess.check_output(cmd,text=True)
import numpy as np
r['layout_inverse_matches_snapshot']={}
for name in ['graph_bnp','train_paths']:
 a=np.load(R/f'layout_{name}.npz')['inv'];b=np.fromfile(V/'data'/f'{name}.inv',dtype='u4');assert np.array_equal(a,b);r['layout_inverse_matches_snapshot'][name]=True
(P/'provenance.json').write_text(json.dumps(r,indent=2))
