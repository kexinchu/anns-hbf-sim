import socket,urllib.request,concurrent.futures,os,json,time,hashlib
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
U='https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin'
F=Path('/dev/shm/hbf_gemm25m_base.f32');N=25_000_000;size=N*800;step=256*1024**2
fd=os.open(F,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size)
def part(i):
 lo=i*step;hi=min(size,lo+step);done=0
 for retry in range(5):
  try:
   req=urllib.request.Request(U,headers={'Range':f'bytes={8+lo+done}-{8+hi-1}'})
   with urllib.request.urlopen(req,timeout=60) as r:
    assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {8+lo+done}-')
    while done<hi-lo:
     x=r.read(min(4*1024**2,hi-lo-done))
     if not x:raise EOFError()
     assert os.pwrite(fd,x,lo+done)==len(x);done+=len(x)
   print('download',i,hi-lo,flush=True);return
  except Exception as e:print('retry',i,repr(e),flush=True);time.sleep(2)
 raise RuntimeError(i)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(part,range((size+step-1)//step)))
os.close(fd)
(P/'data_source.json').write_text(json.dumps(dict(url=U,range=[8,8+size-1],rows=N,dim=200,dtype='float32',file=str(F),bytes=size,scope='Official contiguous first25M corpus; previous local base.10M is not this prefix. No duplication, synthetic padding, or query insertion.'),indent=2))
print('DOWNLOAD COMPLETE',flush=True)
