"""Checks common denominators and reports the decomposition at B44/W2."""
import csv,math
from pathlib import Path
from collections import Counter
folder=Path(__file__).resolve().parent
with (folder/'primary.csv').open() as fp:
    tab=[{k:(v if k in ('group','mode','method','status','e016_status') or not v else float(v)) for k,v in r.items()} for r in csv.DictReader(fp)]
assert len(tab)==158
for r in tab:
    assert math.isclose(1e9*r['wire_gbs'],r['qps']*r['pages_q']*4096)
    assert math.isclose(1e9*r['useful_gbs'],r['qps']*r['distinct_q']*1024)
    assert math.isclose(100,sum(r[k+'_pct'] for k in ('residual','other_gpu','core_free','contention','idle')),abs_tol=1e-6)
    assert r['useful_gbs']<=r['wire_gbs']<=3000
    assert 0<=r['write_duty_pct']<=r['media_pct']<=100.00000001
    assert math.isclose(r['no_media_qps'],r['qps']/(1-(r['idle_pct']+r['contention_pct'])/100),rel_tol=1e-8)
    assert r['e016_status']=='ok' or r['e016_mean_ms']>10 or r['vram_gib']>7
print(Counter(r['status'] for r in tab))
def get(g,m,b,w):
    return next(r for r in tab if r['group']==g and r['method']==m and r['b']==b and r['w']==w)
for g,b in [('geometric',32),('boundary',44),('boundary',48),('geometric',64)]:
    a=get(g,'serial',b,1)
    h=get(g,'prefetch',b,2)
    c=get(g,'early',b,2)
    print(g,b,'w2',h['status'],round(h['vram_gib'],3))
    print('same B QPS',*[round(r['qps'],2) for r in [a,h,c]],'w2 vs w1 %',round((h['qps']/a['qps']-1)*100,3))
    print('wire duty, media service %, wire when serving, payload %, QPS at 3 TB/s',*[round(h[k],3) for k in ('write_duty_pct','media_pct','wire_when_serving','useful_share_pct')],round(3e12/(4096*h['pages_q'])))
    print('QPS change %',{k:round((v/h['qps']-1)*100,3) for k,v in h.items() if k.endswith('_qps') and v})
    print('split vs intact front ms, direct idle, contention',[(r['front_ms'],r['exposed_ms'],r['contention_ms']) for r in (h,c)])
    print('P99, mean, GB/s',h['query_p99_ms'],h['mean_ms'],h['useful_gbs'],h['wire_gbs'])
print('PASS')
