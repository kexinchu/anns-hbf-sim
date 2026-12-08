import socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;S=P/'strict'
for kind in ['gpu_half','io_half']:
 T=P/kind;T.mkdir(exist_ok=True)
 r=(S/'replay.py').read_text().replace("[(4096,0.)]+[(b,t) for b in (256,1024,4096) for t in (12.,20.)]","[(512,12.)]").replace('scenarios=7','scenarios=1')
 if kind=='gpu_half':
  r=r.replace('assert len(rows)==127','''assert len(rows)==127
for r in rows:
 for g in r['producer']['groups']:
  g['wall_ms']-=g['gpu_ms']*.5;g['gpu_ms']*=.5
 for u in r['units']:
  u['group_wall_ms']-=u['group_ms']*.5;u['group_ms']*=.5
  for c in u['chunks']:
   c['admit_ms']*=.5;c['fused_ms']*=.5
 for k in r['selection']['fused']:r['selection']['fused'][k]*=.5
''')
 else:r=r.replace('m=Bank(banks,tr);clock=0.','m=Bank(banks,tr/2,bw=6e12);clock=0.').replace("int(bank_counts.max())*tr/1000","int(bank_counts.max())*tr/2000").replace('link_only_ms=cold*4096/3e9','link_only_ms=cold*4096/6e9')
 (T/'replay.py').write_text(r)
 for n in ['bank_model.cpp','libbank.so']:
  if not (T/n).exists():(T/n).symlink_to(S/n)
 for n in ['integrated','traces','run_gpu.py']:
  if not (T/n).exists():(T/n).symlink_to(P/n,target_is_directory=(P/n).is_dir())
 (T/'INTERVENTION.json').write_text(json.dumps(dict(kind=kind,scope='Modeled resource sensitivity at exploratory512banks/12us; no new hardware measurement. GPU-half scales measured GPU-side spans only, preserving CPU route/prepare and host envelope remainder; IO-half halves sense latency and doubles link bandwidth, preserving banks and budgets.'),indent=2))
