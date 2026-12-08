"""Remote-only genuine extension; exactly two concurrent official downloads."""
import concurrent.futures as cf
import hashlib,json,os,socket,struct,time,urllib.request
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys01'
root=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
downloads=root/'official-img-shards';downloads.mkdir(exist_ok=True)
urlbase='https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/img_emb/'
def get(shard):
 out=downloads/f'img_emb_{shard}.npy';part=out.with_suffix('.npy.part');meta=out.with_suffix('.json')
 assert not out.exists() and not part.exists() and not meta.exists()
 url=urlbase+out.name;h=hashlib.sha256();size=0
 with urllib.request.urlopen(url,timeout=120) as response,part.open('xb') as dst:
  assert response.status==200
  headers=dict(response.headers);expected=int(response.headers['Content-Length'])
  while True:
   b=response.read(8<<20)
   if not b:break
   dst.write(b);h.update(b);size+=len(b)
  dst.flush();os.fsync(dst.fileno())
 assert size==expected==1024458880
 x=np.load(part,mmap_mode='r');assert x.shape==(1000448,512) and x.dtype==np.dtype('<f2') and x.flags.c_contiguous
 record=dict(shard=shard,url=url,headers=headers,bytes=size,sha256=h.hexdigest(),shape=list(x.shape),dtype=str(x.dtype))
 del x;part.rename(out);meta.write_text(json.dumps(record,indent=2));print('DOWNLOADED',shard,flush=True)
 return record
v=os.statvfs(root);assert v.f_bavail*v.f_frsize>(80<<30)
with cf.ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(get,range(26,33)))
m=json.loads((root/'dataset_manifest.json').read_text());assert m['complete'] and m['rows']==25000000
last=m['segments'][-1];assert last['source'].endswith('img_emb_25.npy') and last['source_rows']==[0,346573]
n,d=32000000,512;out=root/'laion32m.fbin';part=out.with_suffix('.fbin.partial');manifest=root/'dataset32m_manifest.json'
assert not out.exists() and not part.exists() and not manifest.exists()
digest=hashlib.sha256();segments=[];start=time.time()
with part.open('xb') as dst:
 def write(b):dst.write(b);digest.update(b)
 write(struct.pack('<II',n,d))
 with open(m['base_path'],'rb') as src:
  assert struct.unpack('<II',src.read(8))==(25000000,d)
  remain=25000000*d*4
  while remain:
   b=src.read(min(remain,64<<20));assert b;write(b);remain-=len(b)
 done=25000000;segments.append(dict(source=m['base_path'],source_rows=[0,done],output_rows=[0,done],unchanged_bytes=True))
 for shard in range(25,33):
  if done==n:break
  path=Path(last['source']) if shard==25 else downloads/f'img_emb_{shard}.npy'
  x=np.load(path,mmap_mode='r');begin=346573 if shard==25 else 0;take=min(len(x)-begin,n-done);h=hashlib.sha256()
  for lo in range(begin,begin+take,32768):
   b=np.asarray(x[lo:min(begin+take,lo+32768)],dtype='<f4').tobytes();write(b);h.update(b)
  segments.append(dict(source=str(path),source_rows=[begin,begin+take],output_rows=[done,done+take],payload_sha256=h.hexdigest()));done+=take;print('ROWS32',done,flush=True)
 assert done==n;dst.flush();os.fsync(dst.fileno())
assert part.stat().st_size==n*d*4+8;part.rename(out)
result=dict(complete=True,host=socket.gethostname(),base_path=str(out),base=str(out),base_sha256=digest.hexdigest(),rows=n,dim=d,dtype='float32',metric='raw_squared_l2',query_path=m['query_path'],query=m['query_path'],query_sha256=m['query_sha256'],query_rows=10000,old_prefix_rows=25000000,parent_manifest=str(root/'dataset_manifest.json'),segments=segments,official_downloads=records,storage='volatile shm; each real source row used once',bytes=out.stat().st_size,seconds=time.time()-start)
manifest.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
