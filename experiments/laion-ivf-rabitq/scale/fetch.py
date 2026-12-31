"""Resume official LAION image shards at byte boundaries and verify the NPY header."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from prepare import SHARDS, WORK, ROOT

URL='https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/img_emb/img_emb_{}.npy'
CHUNK=32*1024**2

def get_range(job):
    i,start,end,dest=job
    if dest.exists() and dest.stat().st_size==end-start+1:return
    subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--range',f'{start}-{end}',
                    URL.format(i),'-o',str(dest)],check=True)
    if dest.stat().st_size!=end-start+1:raise ValueError(f'bad range {job}')

def expected(path):
    with path.open('rb') as fd:
        assert np.lib.format.read_magic(fd)==(1,0)
        shape,fort,dtype=np.lib.format.read_array_header_1_0(fd)
        assert not fort and dtype==np.float16 and shape[0]>=1_000_000 and shape[1]==512
        return fd.tell()+int(np.prod(shape))*dtype.itemsize

def main():
    zero=WORK/'000.npy'
    if not zero.exists():zero.symlink_to((ROOT/'data/img_emb_0.npy').resolve())
    jobs=[];by_shard={}
    for i in SHARDS[1:]:
        path=WORK/f'{i:03}.npy'
        if path.exists():continue
        partial=path.with_suffix('.partial')
        if not partial.exists():get_range((i,0,127,partial))
        total=expected(partial)
        by_shard[i]=[]
        for start in range(partial.stat().st_size,total,CHUNK):
            job=(i,start,min(start+CHUNK,total)-1,WORK/f'{i:03}.{start}.range')
            jobs.append(job);by_shard[i].append(job)
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures={j:pool.submit(get_range,j) for j in jobs}
        for i,group in by_shard.items():
            partial=WORK/f'{i:03}.partial'
            with partial.open('ab') as dst:
                for job in group:
                    futures[job].result()
                    assert dst.tell()==job[1]
                    with job[3].open('rb') as src:shutil.copyfileobj(src,dst,1024**2)
                    job[3].unlink()
            final=partial.with_suffix('.npy')
            if partial.exists():
                assert partial.stat().st_size==expected(partial)
                partial.replace(final)
            print('ready',i,flush=True)
if __name__=='__main__':main()
