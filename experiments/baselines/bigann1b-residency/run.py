"""Build a resumable official 1B image, then test optimistic quality bounds for resident OPQ/PQ."""
from pathlib import Path
import os,struct,json,time,hashlib,subprocess,concurrent.futures,traceback
import numpy as np
R=Path('/data/bigann1b-gate');R.mkdir(exist_ok=True);os.chdir(R)
base='https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/'
N=10**9;size=8+128*N;chunk=256*1024**2
def fetch(url,out):
 subprocess.run(['curl','-fsSL','--retry','6',url,'-o',str(out)],check=True)
def run():
 fetch(base+'GT_1B/bigann-1B','gt.tmp');os.replace('gt.tmp','gt.bin')
 fetch(base+'bigann/query.public.10K.u8bin','query.tmp');os.replace('query.tmp','query.bin')
 assert Path('gt.bin').stat().st_size==8000008 and struct.unpack('<II',open('gt.bin','rb').read(8))==(10000,100)
 gt=np.memmap('gt.bin','<u4','r',offset=8,shape=(10000,100));ds=np.memmap('gt.bin','<f4','r',offset=4000008,shape=(10000,100))
 q=np.memmap('query.bin','u1','r',offset=8,shape=(10000,128))
 assert gt.max()<N and gt.max()>=100000000 and np.all(ds[:,1:]>=ds[:,:-1])
 print('official GT',gt.shape,'max id',gt.max(),flush=True)
 prefix=Path('/data/bigann100m-gate/base.prefix');start=prefix.stat().st_size
 assert start==12800000008
 fd=os.open('base.bin',os.O_RDWR|os.O_CREAT,0o644);os.ftruncate(fd,size)
 if not Path('prefix.done').exists():
  with prefix.open('rb') as f:
   off=0
   while b:=f.read(8<<20):assert os.pwrite(fd,b,off)==len(b);off+=len(b)
  os.fsync(fd);Path('prefix.done').touch()
 def part(i):
  lo=start+i*chunk;hi=min(size,lo+chunk)-1;done=Path(f'part-{i}.done')
  if done.exists():return
  tmp=Path(f'part-{i}.tmp');hdr=Path(f'part-{i}.headers')
  subprocess.run(['curl','-fsSL','--retry','8','--max-time','900','-D',str(hdr),'-r',f'{lo}-{hi}',base+'bigann/base.1B.u8bin','-o',str(tmp)],check=True)
  assert f'content-range: bytes {lo}-{hi}/{size}' in hdr.read_text().lower() and tmp.stat().st_size==hi-lo+1
  with tmp.open('rb') as f:
   off=lo
   while b:=f.read(8<<20):assert os.pwrite(fd,b,off)==len(b);off+=len(b)
  os.fdatasync(fd);done.touch();tmp.unlink()
 with concurrent.futures.ThreadPoolExecutor(16) as pool:list(pool.map(part,range((size-start+chunk-1)//chunk)))
 os.close(fd);x=np.memmap('base.bin','u1','r',offset=8,shape=(N,128))
 for lo in range(0,len(q),64):
  z=slice(lo,lo+64);assert np.array_equal(((x[gt[z]].astype('i4')-q[z,None])**2).sum(2),ds[z])
 print('all 1M GT distances verified',flush=True)
 import faiss
 faiss.omp_set_num_threads(6)
 train=x[np.random.default_rng(6321).integers(N,size=100000)].astype('f4')
 rows=[]
 for name in ('PQ8','OPQ8,PQ8','OPQ16,PQ16x4','OPQ32,PQ32x2'):
  idx=faiss.index_factory(128,name);idx.train(train);hits=[]
  for lo in range(0,len(q),64):
   z=slice(lo,lo+64);v=x[gt[z]].reshape(-1,128).astype('f4');codes=idx.sa_encode(v);rec=idx.sa_decode(codes).reshape(-1,100,128)
   d=((rec-q[z,None])**2).sum(2)
   # Optimistic tie breaking gives true top10 preference, other 999,999,900 competitors removed.
   hits.extend((np.argsort(d,axis=1,kind='stable')[:,:10]<10).sum(1).tolist())
  rows.append(dict(codec=name,bytes_per_code=idx.sa_code_size(),mean_recall_upper_bound=np.mean(hits)/10))
  Path('screen.json').write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
 print('codec-family screen complete; other families and service frontiers require independent validation',flush=True)
if __name__=='__main__':
 try:run()
 except BaseException:Path('failure.log').write_text(traceback.format_exc());raise
