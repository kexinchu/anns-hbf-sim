"""Remote CPU materialization; immutable old10M prefix plus unused real image shards."""
import os,socket,argparse,json,hashlib,struct,time
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0]=='cloudsys01'
N,D=25000000,512
HOME=Path('/home/kec23008/hbf-nav-budget2g-2026-12-03')
OLD=Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/base.10M.fbin')
SRC=Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION25M/img_emb')
QUERY=Path('/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin')
QUERY_SHA='03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b'
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203'));a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
 audit=json.loads((HOME/'laion_prefix_audit.json').read_text());assert audit['complete'] and audit['all_exact'] and audit['rows_checked']==10004480
 assert hashlib.sha256(QUERY.read_bytes()).hexdigest()==QUERY_SHA
 with OLD.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 assert (n,d)==(10004480,D)
 out=a.root/'laion25m.fbin';tmp=a.root/'laion25m.fbin.partial';manifest=a.root/'dataset_manifest.json'
 assert not out.exists() and not tmp.exists() and not manifest.exists(),'Refuse to overwrite'
 stat=os.statvfs(a.root);need=N*D*4+8;assert stat.f_bavail*stat.f_frsize>need+(16<<30),'Insufficient free backing space'
 t=time.time();digest=hashlib.sha256();segments=[]
 with tmp.open('xb') as dst:
  def write(b):dst.write(b);digest.update(b)
  write(struct.pack('<II',N,D))
  with OLD.open('rb') as src:
   src.seek(8);remain=n*D*4;h=hashlib.sha256()
   while remain:
    b=src.read(min(remain,64<<20));assert b;write(b);h.update(b);remain-=len(b)
  segments.append(dict(source=str(OLD),source_rows=[0,n],output_rows=[0,n],dtype='float32',payload_sha256=h.hexdigest(),unchanged_bytes=True));done=n
  for shard in [8]+list(range(11,26)):
   if done==N:break
   path=SRC/f'img_emb_{shard}.npy';x=np.load(path,mmap_mode='r');assert x.dtype==np.dtype('<f2') and x.shape[1]==D;take=min(len(x),N-done);h=hashlib.sha256()
   for lo in range(0,take,32768):
    b=np.asarray(x[lo:min(take,lo+32768)],dtype='<f4').tobytes(order='C');write(b);h.update(b)
   segments.append(dict(source=str(path),source_rows=[0,take],output_rows=[done,done+take],source_dtype='float16',output_dtype='float32',payload_sha256=h.hexdigest()));done+=take;print('ROWS',done,flush=True)
  assert done==N;dst.flush();os.fsync(dst.fileno())
 assert tmp.stat().st_size==need;tmp.rename(out)
 m=dict(complete=True,host=socket.gethostname(),base=str(out),base_path=str(out),base_sha256=digest.hexdigest(),rows=N,dim=D,dtype='float32',metric='raw_squared_l2',query=str(QUERY),query_path=str(QUERY),query_sha256=QUERY_SHA,query_rows=10000,old_prefix_rows=n,segments=segments,prefix_audit=str(HOME/'laion_prefix_audit.json'),prefix_audit_sha256=hashlib.sha256((HOME/'laion_prefix_audit.json').read_bytes()).hexdigest(),query_identity='Unchanged bytes from previous10M experiment on bothcloudsys01/02',storage='volatile /dev/shm; inputs untouched; no replicated vectors',bytes=need,seconds=time.time()-t)
 manifest.write_text(json.dumps(m,indent=2));print(json.dumps(m),flush=True)
if __name__=='__main__':main()
