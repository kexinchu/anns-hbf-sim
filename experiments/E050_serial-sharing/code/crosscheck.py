"""Cross-check the full SG3 backend. Retain complete batches for long traces."""
from record import *
import numpy as np,concurrent.futures as cf
from clock import verified,exe
out=Path(sys.argv[1])
jobs=[]
for rid in sys.argv[2:]:
    src=E/'results'/rid/'raw'
    for h in json.loads(verified(src/'manifest.json').read_text())['jobs']:
        if h['status']=='vram':continue
        name=h['name'];b=h['B'];m=h['method']
        if b not in {'bang':{64,256,384,448},'ivf':{112,120},'fusion':{96},'spann':{160,128},'rummy':{8,16}}[m]:continue
        jobs.append((src,h))
def one(job):
    src,h=job;name=h['name']
    tab=verified(src/(name+'.txt'));sq=ROOT/h['sq_file']
    assert sha(sq)==h['packed']
    costs=np.loadtxt(tab,dtype='i8',ndmin=2)
    if h['method'] in ('spann','rummy'):
        costs=costs[costs[:,1]==0]
        tab=out/(name+'.txt');np.savetxt(tab,costs,fmt='%d')
        fast=subprocess.check_output([exe,tab,sq,'1','fast'])
        assert json.loads(fast)['batches'][0]==json.loads(verified(src/(name+'.json')).read_text())['batches'][0]
    else:fast=verified(src/(name+'.json')).read_bytes()
    full=subprocess.check_output([exe,tab,sq,'1','full'])
    (out/(name+'.fast.json')).write_bytes(fast)
    (out/(name+'.full.json')).write_bytes(full)
    d=json.loads(full);assert d['pages']==costs[:,0].sum()
    print(name,d['pages'],len(d['batches']),fast==full,flush=True)
    return fast==full
verified(exe)
with cf.ThreadPoolExecutor(10) as pool:
    assert jobs and all(list(pool.map(one,jobs)))
