"""Exploratory midpoint sweep, retained separately from the initial six scenarios."""
import socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;S=P/'strict';T=P/'intermediate';T.mkdir(exist_ok=True)
r=(S/'replay.py').read_text().replace("[(4096,0.)]+[(b,t) for b in (256,1024,4096) for t in (12.,20.)]","[(b,t) for b in (512,2048) for t in (12.,20.)]").replace('scenarios=7','scenarios=4')
(T/'replay.py').write_text(r)
a=(S/'service_audit.py').read_text().replace('[(256,12.),(256,20.),(1024,12.),(1024,20.),(4096,12.),(4096,20.)]','[(512,12.),(512,20.),(2048,12.),(2048,20.)]')
(T/'service_audit.py').write_text(a)
for n in ['bank_model.cpp','libbank.so']:
 if not (T/n).exists():(T/n).symlink_to(S/n)
for n in ['integrated','traces','run_gpu.py']:
 if not (T/n).exists():(T/n).symlink_to(P/n,target_is_directory=(P/n).is_dir())
(T/'EXPLORATORY.json').write_text(json.dumps(dict(reason='Initial coarse sweep shows that bank parallelism strongly changes relative I/O service. Add both intermediate powers of two (512 and2048) at both sense latencies to locate boundaries, retain every result. This is exploratory parameter mapping, not recovered hardware calibration or independent confirmation.'),indent=2))
