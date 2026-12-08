import json,socket
from pathlib import Path
from types import SimpleNamespace
import run_validate as r
assert socket.gethostname().split('.')[0]=='cloudsys02'
root=Path('/home/kec23008/hbf-nav-residency-2026-12-03');prior=root/'native/semantic-001'
a=SimpleNamespace(**json.loads((prior/'protocol.json').read_text())['arguments'])
for k in ['driver','index','pq','query','hot','critical','page','gt']:setattr(a,k,Path(getattr(a,k)))
a.out=root/'native/allocation-probes-001';a.out.mkdir();a.adj_nodes=65536;a.adj_fraction=None;a.batch=32;a.contexts=4;a.pivot=root/'pivot/pivot_100000'
r.require_semantic(a,prior/'semantic_audit.json');r.allocation(a);print('ALLOCATION PROBES COMPLETE; rankings unconditioned, not a performance comparison',flush=True)
