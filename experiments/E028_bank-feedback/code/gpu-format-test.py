"""CPU invariants of the CUDA format, including all finite FP16 inputs."""
import json
from pathlib import Path
import numpy as np

P=json.loads((Path(__file__).resolve().parents[1]/'configs/gpu.json').read_text())['prefix_bytes']
def transpose(x):
    # The shape is [page, row, dimension//32, lane].
    x=x.copy()
    for j,m in [(1,0x5555),(2,0x3333),(4,0x0f0f),(8,0x00ff)]:
        for i in range(16):
            if i&j:continue
            a,b=x[:,:,i],x[:,:,i+j]
            flip=((a>>j)^b)&m
            a^=flip<<j
            b^=flip
    return x

# 32 pages exercise every bit pattern, including negative zero and subnormals.
x=np.arange(65536,dtype='<u2').reshape(-1,4,16,32)
y=transpose(x)
for i in range(16):
    for j in range(16):
        assert np.array_equal((x[:,:,i]>>j)&1,(y[:,:,j]>>i)&1)
assert np.array_equal(transpose(y),x)
finite=np.isfinite(x.view('<f2'))
for p in P:
    b=p//64
    # Directly construct the format the way a concatenating storage writer would.
    prefix=y[:,:,::-1][:,:,:b].reshape(len(x),-1,32)
    suffix=y[:,:,::-1][:,:,b:].reshape(len(x),-1,32)
    physical=np.concatenate((prefix,suffix),axis=1)
    assert physical.nbytes==len(x)*4096
    assert prefix.nbytes==len(x)*p*4
    decoded=np.zeros_like(y)
    for row in range(4):
        for i in range(16):
            off=row*b+i if i<b else 4*b+row*(16-b)+i-b
            assert (off<4*b)==(i<b)
            decoded[:,row,15-i]=physical[:,off]
    assert np.array_equal(transpose(decoded),x)
    decoded[:,:,:16-b]=0
    partial=transpose(decoded)
    low=partial&0x7fff
    high=np.minimum(low|((1<<(16-b))-1),0x7bff)
    assert np.array_equal(partial>>15,x>>15)
    mag=np.abs(x.view('<f2')[finite])
    assert np.all(low.view('<f2')[finite]<=mag) and np.all(mag<=high.view('<f2')[finite])
print('PASS',len(P),'splits,',x.size,'bit patterns,',finite.sum(),'finite values')
