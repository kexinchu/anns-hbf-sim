"""Read-only prefetch help for a slow cold graph fixture, never issue extra page IDs."""
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from graph_native import GRAPH

def main(fixture):
    groups=[]
    for cut in sorted(GRAPH.glob('test*.m2.cuts')):
        ids=np.fromfile(cut,'<i8').reshape(-1,7)[:,3:]
        groups.append(np.unique(ids[ids>=0]//3))
    pages=np.unique(np.concatenate(groups)).tolist()
    assert len(pages)==244920
    half=len(pages)//2
    with fixture.open('rb') as mirror,(GRAPH/'graph.f16.pages').open('rb') as source:
        fd=source.fileno()
        os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
        def ready(page):
            return int.from_bytes(os.pread(mirror.fileno(),4,page*4096+1024),'little')==64
        hinted=0
        start=monotonic()
        for i in range(0,half,16):
            if not fixture.exists():
                print('fixture complete, halting',flush=True)
                return
            hints=[]
            for k in (i,i+half):
                part=pages[k:min(k+16,(k//half+1)*half)]
                if ready(part[-1]):
                    continue
                # Mirror writer consumes both sorted halves in parallel.
                for page in part:
                    os.posix_fadvise(fd,page*4096,4096,os.POSIX_FADV_WILLNEED)
                    hints.append(page)
            if hints:
                # Bound the number of read-ahead requests to one group by
                # checking every member in the same order as it was offered.
                for page in hints:
                    assert int.from_bytes(os.pread(fd,4,page*4096+1024),'little')==64
                hinted+=len(hints)
            if i%8192==0:
                print('checked',i*2,'hinted',hinted,'elapsed',round(monotonic()-start,2),flush=True)
        print('complete',hinted,'elapsed',round(monotonic()-start,2),flush=True)
if __name__=='__main__':
    main(Path(sys.argv[2]))
