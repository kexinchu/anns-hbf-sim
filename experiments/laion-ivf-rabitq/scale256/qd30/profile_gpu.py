"""Measure device-kernel activity for the real 30M search, separated by microbatch size."""
import json
import mmap
from pathlib import Path

import cupy as cp
import numpy as np
from spill import Spill
from service import OUT


def main():
    dest=Path('build/qd30')
    ep=Spill(30)
    ep.k=512
    ep.params={'fixed':(480,256)}
    ep.freeze_short(480)
    for fixture in (ep.raw,ep.ext):
        fixture._mmap.madvise(mmap.MADV_RANDOM)
    gold=np.load(OUT/'30m.strict.answers.npy')
    rng=np.random.default_rng(72219)
    rows=[(b,int(start)) for b in (1,2,4,8,16)
          for start in 256+b*rng.choice(1024//b,20,replace=False)]
    rng.shuffle(rows)
    def request(b,start):
        ms,ans,_,media=ep.request(start,b,'hbf-256')
        np.testing.assert_array_equal(np.sort(ans,axis=1),np.sort(gold[start-256:start-256+b],axis=1))
        return ms-media
    for b,start in rows:
        request(b,start)
    base=[request(b,start) for b,start in rows]
    cp.cuda.runtime.profilerStart()
    for b,start in rows:
        cp.cuda.nvtx.RangePush(f'qd30/b{b}/{start}')
        request(b,start)
        cp.cuda.nvtx.RangePop()
    cp.cuda.runtime.profilerStop()
    ep.memory()
    info=dict(microbatches=[dict(b=b,start=start,base_nonmedia_ms=t) for (b,start),t in zip(rows,base)],
              peak_gib=ep.peak/(2**30))
    (dest/'kernel-profile.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    main()
