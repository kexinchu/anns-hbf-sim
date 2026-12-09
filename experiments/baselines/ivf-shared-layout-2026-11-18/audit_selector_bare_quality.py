"""Remote bounded audit of actual selector-development sets; no model/test tuning.
Freeze cases specify qid,cells_path and sets[{name,path,positions_key}].
Each set is audited independently; raw page union read once per query.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse,json,hashlib,socket,signal,resource,struct,time
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);a=ap.parse_args();fp=Path(a.freeze);F=json.loads(fp.read_text());fh=sha(fp)
 assert F['authorized'] and F['scope']=='selector_eight_development_only' and len(F['cases'])==8
 assert sha(__file__)==F['source_sha256'];assert 0<F['wall_seconds']<=600
 signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('wall cap')));signal.alarm(F['wall_seconds']);resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,)*2)
 required={F['gpu_complete'],F['gpu_terminal'],F['layout'],F['queries'],F['gt'],F['old_routes']}
 assert required<=set(F['inputs']) and set(F['raw_paths'])<=set(F['raw_stats'])
 def check():
  assert sha(fp)==fh and sha(__file__)==F['source_sha256']
  for p,h in F['inputs'].items():assert sha(p)==h
  for p,s in F['raw_stats'].items():assert stat(p)==s
 check();g=json.loads(Path(F['gpu_complete']).read_text());t=json.loads(Path(F['gpu_terminal']).read_text())
 assert g['complete'] and t['complete'] and t['complete_sha256']==sha(F['gpu_complete']) and t['freeze_sha256']==g['freeze_sha256']
 D=Path(F['output']);assert not D.exists();D.mkdir();layout=np.load(F['layout']);counts,offsets=layout['counts'],layout['offsets'];old=np.load(F['old_routes']);ri={int(q):i for i,q in enumerate(old['query_ids'])}
 raw=[open(p,'rb') for p in F['raw_paths']];query=open(F['queries'],'rb');gt=open(F['gt'],'rb')
 assert struct.unpack('<II',query.read(8))==(10000,128) and struct.unpack('<II',gt.read(8))==(10000,100)
 dtype=np.dtype([('id','<u4'),('v','u1',128)]);rows=[];readbytes=0;start=time.monotonic()
 for case in F['cases']:
  qi=case['qid'];assert qi in ri
  cp=case['cells_path'];assert cp in F['inputs'];cells=np.load(cp)['cells'].astype('i8');assert np.array_equal(cells,old['probes'][ri[qi]])
  ends=np.r_[0,np.cumsum(counts[cells])];sets={}
  for item in case['sets']:
   assert item['path'] in F['inputs'];z=np.load(item['path']);p=np.asarray(z[item['positions_key']])
   assert p.ndim==1 and len(p)==item['R'] and p.dtype.kind in 'iu' and len(np.unique(p))==len(p) and p.min()>=0 and p.max()<ends[-1]
   assert item['name'] not in sets;sets[item['name']]=np.sort(p.astype('i8'))
  union=np.unique(np.concatenate(list(sets.values())));j=np.searchsorted(ends,union,side='right')-1;c=cells[j]
  addr=(c%2).astype('u8')*(1<<50)+offsets[c].astype('u8')*4096+(union-ends[j]).astype('u8')*132
  pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);readbytes+=len(pages)*4096;assert readbytes<=F['raw_page_byte_cap'];cache={}
  for page in map(int,pages):
   f=page>>38;local=page&((1<<38)-1);assert f in (0,1);raw[f].seek(local*4096);buf=raw[f].read(4096);assert len(buf)==4096;cache[page]=buf
  rec=np.empty(len(union),dtype);blob=rec.view('u1').reshape(-1,132)
  for i,ad in enumerate(map(int,addr)):
   page,off=divmod(ad,4096);n=min(132,4096-off);blob[i,:n]=np.frombuffer(cache[page],'u1',n,off)
   if n<132:blob[i,n:]=np.frombuffer(cache[page+1],'u1',132-n)
  query.seek(8+128*qi);q=np.frombuffer(query.read(128),'u1').astype('i4');gt.seek(8+400*qi);truth=np.fromfile(gt,'<u4',100)
  delta=rec['v'].astype('i4')-q;dist=(delta*delta).sum(1,dtype='i8');ids=rec['id'];assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids)
  for name,pos in sets.items():
   ix=np.searchsorted(union,pos);top=ix[np.lexsort((ids[ix],dist[ix]))[:10]]
   rows.append(dict(qid=qi,name=name,R=len(pos),hits=int(np.isin(ids[top],truth[:10]).sum()),top10_ids=ids[top].tolist(),top10_distances=dist[top].tolist(),pages=len(np.unique(np.r_[addr[ix]//4096,(addr[ix]+131)//4096])),positions_i64_sha256=hashlib.sha256(pos.tobytes()).hexdigest()))
  print('AUDITED',qi,flush=True)
 for f in raw+[query,gt]:f.close()
 check();out=dict(complete=True,freeze_sha256=fh,rows=rows,raw_read_bytes=readbytes,elapsed_seconds=time.monotonic()-start,scope='Eight already exposed selector-development queries; actual strict raw quality, not512 qualification')
 with (D/'complete.json').open('x') as f:json.dump(out,f,indent=2);f.flush();os.fsync(f.fileno())
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
