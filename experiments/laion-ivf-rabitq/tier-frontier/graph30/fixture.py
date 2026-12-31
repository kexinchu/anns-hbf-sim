"""Warm real fixture bytes in a sparse tmpfs mirror, outside measured serving.

The simulator always starts each modeled batch cold. This mirror only shortens
the functional CPU fixture's H2D input path while the graph index is out of RAM.
Unseen addresses continue to fetch from the complete HBF image.
"""
import argparse
import concurrent.futures
import os
from pathlib import Path
import numpy as np


def copy(inputs, image, output):
    nodes=np.unique(np.concatenate([
        np.fromfile(path,'<i8').reshape(-1,7)[:,3:].ravel() for path in inputs]))
    pages=np.unique(nodes[nodes>=0]//3)
    src=os.open(image,os.O_RDONLY)
    tmp=output.with_suffix('.partial')
    dst=os.open(tmp,os.O_RDWR|os.O_CREAT|os.O_TRUNC,0o600)
    os.ftruncate(dst,os.fstat(src).st_size)
    os.posix_fadvise(src,0,0,os.POSIX_FADV_RANDOM)
    def write(group):
        for page in group:
            at=int(page)*4096
            data=os.pread(src,4096,at)
            assert len(data)==4096 and int.from_bytes(data[1024:1028],'little')==64
            assert os.pwrite(dst,data,at)==4096
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write,np.array_split(pages,128)))
    for x in pages[::max(1,len(pages)//1024)]:
        at=int(x)*4096
        assert os.pread(src,4096,at)==os.pread(dst,4096,at)
    os.close(src)
    os.close(dst)
    os.replace(tmp,output)
    print(f'{len(pages):,} actual 4 KiB pages from {len(nodes)-1:,} distinct parents',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,default=Path('build/tier30/graph'),nargs='?')
    args=parser.parse_args()
    root=args.root
    inputs=[ok.with_suffix('.cuts') for ok in root.glob('test*.m2.ok')]
    assert inputs
    copy(inputs,root/'graph.f16.pages',Path('/dev/shm/anns-hbf-laion30.fixture'))
