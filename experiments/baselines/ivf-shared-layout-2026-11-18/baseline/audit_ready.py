"""Remote-only analytical tests; synthetic inputs audit causality, not application gains."""
import socket,json
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
from legacy_simulate import simulate,checks
checks()
rows=[]
for tr in (1.,2.72,12.,20.):
 for n in (16,128,1024):
  pages={p:4096 for p in range(n)}
  cfg=dict(banks=256,channels=16,tr=tr,cbw=24000.,slots=2,full=True,outstanding=32)
  full=simulate([pages],**cfg)
  staged=sum(simulate([{p:4096 for p in range(i,min(n,i+16))}],**cfg)['service_us'] for i in range(0,n,16))
  # Physical first-use read floor for arbitrary globally balanced mapping.
  tau=4096/24000
  lower=max(k*tr+((max(0,n-(k-1)*256)+15)//16)*tau for k in range(1,(n+255)//256+1))
  assert full['service_us']+1e-8>=lower
  rows.append(dict(sense_us=tr,pages=n,all_ready_us=full['service_us'],artificial_chunks16_us=staged,resource_lower_us=lower))
print(json.dumps(dict(host=socket.gethostname(),legacy_checks='PASS',scope='analytic synthetic causality tests, no application claim',rows=rows),indent=2))
