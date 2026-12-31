"""Hint read-only posting extents of the currently verified batch to the OS page cache."""
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

source=Path('build/tier30/spann')
run=Path(sys.argv[1])
marker=(sys.argv[2] if len(sys.argv)>2 else 'verified real returns and candidate scores for batch')
with np.load(source/'staged/p35.npz') as data:
    ranks,active=data['selected_heads'],data['active']
with np.load(source/'directory.npz') as data:
    sectors=data['offsets'].astype('i8')
seen=set()
with (source/'posting.f16.img').open('rb') as fp:
    while True:
        status=json.loads((run/'run.json').read_text())['status']
        if status not in ('pending','running'):
            break
        completed=re.findall(re.escape(marker)+r' (\d+)',(run/'raw/run.log').read_text())
        b=int(completed[-1])+1 if completed else 0
        if b>=32: break
        if b not in seen:
            ix=slice(b*64,b*64+64)
            heads=np.unique(ranks[ix][active[ix]])
            for h in heads:
                start,end=map(int,sectors[h:h+2])
                os.posix_fadvise(fp.fileno(),4096*start,4096*(end-start),os.POSIX_FADV_WILLNEED)
            print('requested read-ahead for batch',b,len(heads),'lists',flush=True)
            seen.add(b)
        time.sleep(1)
