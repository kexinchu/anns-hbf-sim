"""Cross-check the online 16-channel observer via an offline union over trace edges."""
import csv
from build import *
out=Path(sys.argv[1])
exe=BIG/'wire64-001/clock'
arc=E/'results/wire64-001/raw'
assert sha(exe)==json.loads((arc/'build.json').read_text())['hashes'][str(exe)]
inp=Path('/data/anns-hbf-e039-order/order-clock-001/list_fp32')
for n in (1,64,4096,20000):
    target=out/str(n)
    subprocess.run([str(exe),'--gpu-sq',str(inp),'0','2','0',str(target),str(n)],check=True)
    a=json.loads((target/'stats.json').read_text())
    assert a['delivered']==n and a['drained']
    with (target/'trace.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==n
    starts=[]; ends=[]; by=[[] for _ in range(16)]
    for r in rows:
        t=int(r['response']);end=int(r['done'])-3000
        assert end-t==21334
        by[int(r['page'])%16].append((t,end))
        starts.append((t,1));ends.append((end,-1))
    for c in by:
        c.sort()
        assert all(x[1]<=y[0] for x,y in zip(c,c[1:]))
    hist=[0]*17;active=0;prev=0
    for time,d in sorted(starts+ends):
        hist[active]+=time-prev;prev=time
        active+=d
        assert 0<=active<=16
    assert not active and sum(hist[1:])==a['wire_any_ps']
    assert sum(i*t for i,t in enumerate(hist))==a['link_busy_ps']
    print(n,sum(hist[1:]),a['link_busy_ps'],flush=True)
