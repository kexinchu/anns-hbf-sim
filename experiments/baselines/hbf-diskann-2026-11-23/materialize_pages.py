"""Remote tmpfs backing store, NOT a measured HBF device or GPU cache."""
from pathlib import Path
import numpy as np,struct,json,os
p=Path(__file__).resolve().parent
n=10004480;stride=2308
target=Path('/dev/shm/hbf-diskann-kec23008-20261123')
target.mkdir(exist_ok=True)
out=target/'laion_disk.index'
required=(n+1)*4096
fs=os.statvfs(target)
if not out.exists() and fs.f_bavail*fs.f_frsize<required+1024**3:raise RuntimeError('Insufficient tmpfs capacity')
packed=np.memmap(p/'laion_disk.bin',dtype=np.uint8,mode='r',shape=(n,stride))
pages=np.memmap(out,dtype=np.uint8,mode='w+',shape=(n+1,4096))
with open(p/'laion_disk.index','rb') as f:pages[0]=np.frombuffer(f.read(4096),np.uint8)
for start in range(0,n,16384):
    end=min(start+16384,n);pages[start+1:end+1,:stride]=packed[start:end]
    if start%1048576==0:print('MATERIALIZE',start,flush=True)
pages.flush()
sample=np.random.default_rng(123).integers(0,n,size=1024)
assert np.array_equal(pages[sample+1,:stride],packed[sample])
base=np.memmap('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin',dtype=np.uint8,offset=8,shape=(n,2048))
assert np.array_equal(packed[sample,:2048],base[sample])
json.dump({'path':str(out),'bytes':required,'sampled_raw_vectors_equal':1024,'same_packed_nodes':True,
           'serves_as':'host-memory HBF backing contents, not GPU cache, not HBF timings'},open(p/'materialized_manifest.json','w'),indent=2)
print('MATERIALIZE_DONE',out,flush=True)
