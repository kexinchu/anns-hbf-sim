"""Independent CUPTI sensitivity at a selected L on the same held-out queries."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path('build/tier30/graph')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'graph'))
from replay import kernels, stages, simulate, INVALID

p=argparse.ArgumentParser()
p.add_argument('L',type=int)
p.add_argument('--pq',choices=(128,224),type=int,default=128)
args=p.parse_args()
group='test' if args.pq==128 else 'test224'
source=lambda suffix: ROOT/f'{group}.L{args.L}.r0.m1.{suffix}'
assert source('ok').is_file()
n,b=1024,4
data=np.fromfile(source('parents'),dtype='<u4')
at=0; trace=[]
while at<len(data):
    nrow=int(data[at])
    assert nrow>0
    at+=1
    t=data[at:at+b*nrow].reshape(nrow,b)
    assert np.all((t<30000000)|(t==INVALID))
    trace.append(t)
    at+=b*nrow
assert at==len(data) and len(trace)==n//b
activities=kernels(source('kernels'),n)
w=[stages(k,parents) for k,parents in zip(activities,trace)]
service,gpu,pages=simulate(w)
np.testing.assert_array_equal(pages,[len(np.unique(a[a!=INVALID]//3)) for a in trace])
ids=np.fromfile(source('ids'),dtype='u8').reshape(n,10)
gt=np.load('build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
out=dict(L=args.L,pq_bytes=args.pq,queries=n,gpu_device_ms=gpu.mean(),gpu_device_hbf_qps=n*1000/service.sum(),
    exposed_wait_ms=(service-gpu).mean(),pages_q=pages.sum()/n,
    recall=(ids[:,:,None]==gt[:,None,:]).any(1).sum()/(10*n))
source('device.json').write_text(json.dumps(out,indent=2)+'\n')
points=[json.loads(p.read_text()) for p in sorted(ROOT.glob('test*.m1.device.json'))]
with (ROOT/'cupti_device.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(out))
    writer.writeheader()
    writer.writerows(points)
print(out)
