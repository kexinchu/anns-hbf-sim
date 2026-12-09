"""Root-authorized no-page-cache workspace probes; not calibration or performance."""
import json,socket
from pathlib import Path
from types import SimpleNamespace
import run_validate as v
assert socket.gethostname().split('.')[0]=='cloudsys02'
native=v.ROOT/'native';ranks=v.ROOT/'rankings_conditioned_frontier002_K65536_M342486';pivot=v.ROOT/'pivot/pivot_100000'
a=SimpleNamespace(driver=native/'driver',out=native/'allocation-frontier-probes-001',gpu=1,case_timeout=1200,index=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index'),pq=Path('/home/kec23008/hbf-diskann-2026-11-23/laion256_pq'),query=Path('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'),gt=None)
v.require_semantic(a,native/'semantic-frontier-001/semantic_audit.json');pg=json.loads((native/'pivot-semantic-frontier-001/pivot_semantic_audit.json').read_text());assert pg['passed'] and pg['identity']==v.semantic_identity(a) and pg['pivot_identity']=={n:v.sha(pivot/n) for n in ['nav_index','nav_index.data','map.txt']}
a.out.mkdir(exist_ok=False)
common={'BC_DEFER_RAW':'1'}
arms={'codes_page':common,'hotadj_page':dict(common,BC_ADJ_CACHE_IDS=str(ranks/'residual_hot.u32'),BC_ADJ_CACHE_NODES='65536'),'criticaladj_page':dict(common,BC_ADJ_CACHE_IDS=str(ranks/'critical_waves.u32'),BC_ADJ_CACHE_NODES='65536'),'pivot_page':dict(common,BC_NAV_PREFIX=str(pivot))}
rows={}
for name,e in arms.items():
 z=v.run_case(a,'probe_'+name,e,1536,128,4096,128,32,4,4*v.GiB,trace=False,reps=1,warmups=0)
 rows[name]=dict(algorithm_device_peak_bytes=z['algorithm_device_peak_bytes'],proposed_page_capacity=max(0,(4*v.GiB-z['algorithm_device_peak_bytes']-v.N*4-64*v.MiB)//4096),environment=e)
 v.dump(a.out/'probes.json',dict(complete=False,identity=v.semantic_identity(a),rows=rows,scope='Actual no-page-cache workspace peak; capacity estimate only, no calibration/performance claim'))
v.dump(a.out/'probes.json',dict(complete=True,identity=v.semantic_identity(a),rows=rows,scope='Actual no-page-cache workspace peak; capacity estimate only, page-cache populated allocation must still be verified'))
