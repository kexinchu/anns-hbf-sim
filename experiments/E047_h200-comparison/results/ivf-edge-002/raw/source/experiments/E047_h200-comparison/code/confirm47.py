"""Select additional winners to replay unchanged through the original SG3 path."""
from analyze47 import *
dest=Path(sys.argv[1])
match=sys.argv[2]
source=['sweep-pair-001'] if match=='spann' else ['sweep-ivfedge-001','sweep-mixed-001']
table=[r for rid in source for r in rows(rid) if r['status']=='pass']
checks=[]
for m in (['spann'] if match=='spann' else ['ivf','fusion']):
    winner=max([r for r in table if r['method']==m],key=lambda r:r['qps'])
    checks.append(winner['run']+':'+winner['label'])
if match=='spann' and 'sweep-pair-001:spann_b64_w2' not in checks:checks.append('sweep-pair-001:spann_b64_w2')
(dest/'checks.json').write_text(json.dumps(checks))
subprocess.run([sys.executable,'-B',E/'code/check47.py',dest,'build-001',*checks],check=True)
