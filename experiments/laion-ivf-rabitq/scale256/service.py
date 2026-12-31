"""Strict Top-256 service samples. Replay the same open arrivals for all media."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import cupy as cp
from bench import Bench, WORK, S
from run import recall

OUT=Path('build/laion-ivf/strict256')
OUT.mkdir(exist_ok=True)
DISK=Path(os.environ.get('ANN_NVME_DIR','/data/laion-strict256'))
def small(count):
    return Bench(count,disk_path=DISK/f'{count}m.f16')

MODES=['vram-exact','dram','nvme','hbf-256','hbf-feedback-all']
BATCH=(1,2,4,8,16,32,64,128)

def freeze(ep,b,p):
    original=Bench.search.__get__(ep)
    file=OUT/f'{ep.count}m.p{p}.shared.npz'
    if not file.exists():
        rows=[]; scores=[]
        for i in range(0,1280,32):
            ids,ap=original(i,32,p,256)
            rows.append(ids.get()); scores.append(ap.get())
        np.savez(file,ids=np.concatenate(rows),approx=np.concatenate(scores))
    trace=np.load(file)
    frozen_ids=cp.asarray(trace['ids']); frozen_scores=cp.asarray(trace['approx'])
    def search(start,b,p,r):
        original(start,b,p,r)
        return frozen_ids[start:start+b],frozen_scores[start:start+b]
    ep.search=search

def measure(ep,mode,b,p):
    ep.params={'fixed':(p,256)}
    for i in [0,128]: ep.request(i,b,mode)
    times=[]; pages=[]; media=[]; codes=[]; code_media=[]; outputs=[]
    for start in range(256,1280,b):
        ms,ids,n,io=ep.request(start,b,mode)
        times.append(ms); pages.append(n/b); media.append(io)
        codes.append(getattr(ep,'code_pages',0)/b)
        code_media.append(getattr(ep,'code_ms',0))
        outputs.append(ids)
    ep.memory()
    ids=np.concatenate(outputs)
    ref=OUT/f'{ep.count}m.strict.answers.npy'
    if ref.exists(): assert np.array_equal(np.sort(np.load(ref),axis=1),np.sort(ids,axis=1)),(mode,b)
    else: np.save(ref,ids)
    row=dict(n=ep.count,mode=mode,b=b,p=p,times=times,pages=np.mean(pages),media_ms=np.mean(media),
             code_pages=np.mean(codes),code_media_ms=np.mean(code_media),recall=recall(ids,ep.truth[256:]),peak=ep.peak/2**30)
    (OUT/f'{ep.count}m.{mode}.{b}.json').write_text(json.dumps(row))
    print(mode,b,p,round(np.mean(times),3),round(row['recall'],4),flush=True)

if __name__=='__main__':
    count=int(sys.argv[1]); ep=small(count)
    if count==1 and ('vram-exact' in sys.argv[2:] or not sys.argv[2:]):ep.device_corpus=cp.asarray(ep.raw)
    ep.raw[:,0,0].astype('f8').sum()
    p=json.loads((S/'results'/f'{count}m.cal.json').read_text())['picked']['hbf-256'][0]
    for mode in sys.argv[2:] or MODES:
        if mode=='vram-exact' and count!=1:continue
        if mode=='dram':
            fixture=ep.raw
            ep.raw=np.array(fixture)
        for b in BATCH:
            freeze(ep,b,p); measure(ep,mode,b,p)
        if mode=='dram':ep.raw=fixture
        if mode=='vram-exact': ep.device_corpus=None;cp.get_default_memory_pool().free_all_blocks();ep.peak=0
