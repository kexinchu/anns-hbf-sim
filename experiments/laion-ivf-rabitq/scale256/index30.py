"""Stream native short-index arrays and page-pack the 7-bit refinements by ID."""
import json
import struct
import sys
from pathlib import Path
import numpy as np
from prepare import N, D, WORK, REF, path, ivf_file_arrays

def create(ids,tag):
    shards=[ivf_file_arrays(path(i)) for i in ids]
    dst=WORK/f'{tag}.short.bin'
    if not dst.exists():
        header=bytearray(REF.open('rb').read(41))
        for offset,value in [(0,len(ids)*N),(16,len(ids)*1024),(24,0)]:
            struct.pack_into('<Q',header,offset,value)
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:
            f.write(header)
            for s in shards:s[0].tofile(f)
            f.write(b'\0')
            shards[0][2].tofile(f)
            for s in shards:s[3].tofile(f)
            for s in shards:s[4].tofile(f)
            for i,s in zip(ids,shards):
                offset=s[4].ctypes.data-s[4].base.ctypes.data+s[4].nbytes
                np.memmap(path(i),'u1','r',offset=offset,shape=(12*N,)).tofile(f)
            for s in shards:s[6].tofile(f)
            for j,s in enumerate(shards):(s[1]+j*np.uint32(N)).astype('u4').tofile(f)
            f.write(struct.pack('<IQ',0x31525052,len(ids)*1024*D*4))
            for i in ids:
                with path(i).open('rb') as src:
                    src.seek(-1024*D*4,2);f.write(src.read())
        tmp.replace(dst)
    dst=WORK/f'{tag}.refine.pages'
    if not dst.exists():
        tmp=dst.with_suffix('.tmp')
        pages=np.empty((N,512),'u1')
        with tmp.open('wb') as f:
            for j,s in enumerate(shards):
                order=np.argsort(s[1])
                pages[:,0:64]=s[4][order].view('u1')
                pages[:,64:448]=s[5][order]
                pages[:,448:456]=s[6][order].view('u1')
                lists=np.repeat(np.arange(j*1024,(j+1)*1024,dtype='i4'),s[0].astype('i8'))
                pages[:,456:460]=lists[order].reshape(-1,1).view('u1')
                pages[:,460:]=0
                pages.tofile(f)
        tmp.replace(dst)
    np.save(WORK/f'{tag}.centers.npy',np.concatenate([s[3] for s in shards]))

if __name__=='__main__':
    ids=json.loads((WORK/'30m.shards.json').read_text())[:int(sys.argv[1])]
    create(ids,f'{len(ids)}m')
