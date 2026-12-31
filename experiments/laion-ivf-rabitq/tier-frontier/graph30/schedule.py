"""Choose a worklist range on independent queries; run two reverse-order held-out sweeps."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import sleep
import numpy as np

ROOT=Path('build/tier30/graph')
SCRIPT=Path(__file__).with_name('run.sh')

def run(width,group,count,L,rep):
    env={**os.environ,'PQ_BYTES':str(width),'GROUP':group,'QUERIES':str(count),'REP':str(rep)}
    subprocess.run(['bash',SCRIPT,str(L)],check=True,env=env)
    label=group+('224' if width==224 else '')
    path=ROOT/f'{label}.L{L}.r{rep}.m2.ids'
    result=np.fromfile(path,dtype='u8').reshape(count,10)
    assert np.all(result<30_000_000)
    gt=np.load('build/laion-ivf/scale/data/30m.gt.npy',mmap_mode='r')
    gt=gt[:count] if group=='cal' else gt[256:256+count]
    return (result[:,:,None]==gt[:,None,:]).any(1).sum()/(count*10)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('width',choices=(128,224),type=int)
    a=p.parse_args()
    width=a.width
    folder=ROOT if width==128 else ROOT/'pq224'
    pq=folder/'laion_pq_compressed.bin'
    while not ((ROOT/'graph.f16.pages').is_file() and (ROOT/'laion_disk_metadata.bin').is_file()
            and pq.is_file() and pq.stat().st_size==30_000_000*width+8):
        sleep(5)
    calibration={}
    for L in [12,24,48,96,192,384,512]:
        calibration[L]=float(run(width,'cal',256,L,0))
        print('cal',width,L,calibration[L],flush=True)
        if len(calibration)>=3 and calibration[L]>=0.965: break
    threshold=0.95
    upper=next((L for L,r in calibration.items() if r>=threshold),max(calibration))
    lower=max([L for L in calibration if L<upper],default=10)
    lo=calibration.get(lower,0.9); hi=calibration[upper]
    center=(lower+upper)/2 if hi<=lo else lower+(upper-lower)*max(0.,min(1.,(threshold-lo)/(hi-lo)))
    step=2 if upper<=48 else (4 if upper<=96 else 8)
    center=int(round(center/step))*step
    grid={12,lower,upper,min(512,2*upper),max(10,center-step),max(10,center),min(512,center+step)}
    perm=list(map(int,np.random.default_rng(99).permutation(sorted(grid))))
    configuration=dict(pq_bytes=width,calibration=calibration,grid=sorted(grid),rep0=perm,rep1=perm[::-1])
    (folder/'selection.json').write_text(json.dumps(configuration,indent=2)+'\n')
    for rep,ls in [(0,perm),(1,perm[::-1])]:
        for L in ls:
            score=run(width,'test',1024,L,rep)
            print('test',width,L,rep,score,flush=True)
