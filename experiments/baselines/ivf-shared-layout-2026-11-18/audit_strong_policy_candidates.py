"""Remote CPU audit of frozen train/cal/test actual selected sets. No policy fitting."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,socket,struct,time,resource
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate')
KS=(20000,50000,100000)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def main():
 assert socket.gethostname()=='kexin-server'
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);a=ap.parse_args();F=load(a.freeze);fh=sha(a.freeze)
 assert F['authorized'] and F['source_sha256']==sha(__file__)
 assert F['r_values']==list(KS)
 L=F['limits'];resource.setrlimit(resource.RLIMIT_AS,(L['memory_bytes'],L['memory_bytes']))
 required={F['gpu_complete'],F['gpu_terminal'],F['membership'],F['routes_path'],str(B/'imi-layout.npz'),str(R/'legacy_simulate.py'),str(B/'query.bin'),str(B/'gt.bin')}
 assert required<=set(F['input_sha256']) and set(F['raw_paths'])<=set(F['input_stats'])
 start=time.monotonic()
 def check():
  assert time.monotonic()-start<L['wall_seconds']
  assert sha(a.freeze)==fh and sha(__file__)==F['source_sha256']
  for p,h in F['input_sha256'].items():assert sha(p)==h
  for p,s in F['input_stats'].items():assert stat(p)==s
 check();gpu=load(F['gpu_complete']);assert gpu['complete']
 terminal=load(F['gpu_terminal']);assert terminal['complete'] and terminal['returncode']==0 and terminal['error'] is None
 assert terminal['complete_sha256']==sha(F['gpu_complete']) and terminal['freeze_sha256']==gpu['freeze_sha256']
 membership=load(F['membership']);qids=F['query_ids'];assert len(qids)==len(set(qids))
 # Parent freeze explicitly determines which split is visible in this phase.
 assert F['phase'] in ('development','test')
 assert qids==(membership['train_ids']+membership['calibration_ids'] if F['phase']=='development' else membership['test_ids'])
 assert qids==gpu['query_ids']
 routes=np.load(F['routes_path']);ri={int(q):i for i,q in enumerate(routes['query_ids'])}
 gpu_dir=Path(F['gpu_complete']).parent
 assert Path(F['candidate_dir'])==gpu_dir
 assert sha(gpu_dir/'rows.jsonl')==gpu['rows_sha256']
 grow=[json.loads(x) for x in (gpu_dir/'rows.jsonl').read_text().splitlines()]
 expected={(x['qid'],x['R']):x['positions_sha256'] for x in grow}
 assert len(expected)==3*len(qids) and len(grow)==9*len(qids)
 assert all(x['positions_sha256']==expected[x['qid'],x['R']] for x in grow)
 D=Path(F['output']);assert not D.exists();D.mkdir();(D/'arms').mkdir()
 layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets']
 from legacy_simulate import simulate
 rawpaths=list(map(Path,F['raw_paths']));raw=[p.open('rb') for p in rawpaths]
 gt=(B/'gt.bin').open('rb');queries=(B/'query.bin').open('rb')
 assert struct.unpack('<II',gt.read(8))==(10000,100) and struct.unpack('<II',queries.read(8))==(10000,128)
 rows=[];readbytes=0;dt=np.dtype([('id','<u4'),('v','u1',128)])
 try:
  for qi in qids:
   assert time.monotonic()-start<L['wall_seconds'];sets={};bindings={}
   for k in KS:
    p=Path(F['candidate_dir'])/f'q{qi}_r{k}.npz';assert sha(p)==gpu['candidate_sha256'][p.name];z=np.load(p)
    assert int(z['query_id'])==qi and int(z['r'])==k
    pos=z['positions'];assert pos.dtype==np.dtype('i4') and pos.shape==(k,) and np.all(np.diff(pos)>0)
    if not sets:cells=z['cells'].astype('i8');ends=np.r_[0,np.cumsum(counts[cells])]
    assert np.array_equal(cells,z['cells']) and np.array_equal(ends,z['ends'])
    assert len(cells)==len(np.unique(cells))==317 and np.all((cells>=0)&(cells<len(counts)))
    assert np.array_equal(cells,routes['probes'][ri[qi]]) and pos[0]>=0 and pos[-1]<ends[-1]
    assert ah(pos)==expected[qi,k]
    sets[k]=pos.copy();bindings[str(p)]=sha(p)
   nested=bool(np.isin(sets[20000],sets[50000]).all() and np.isin(sets[50000],sets[100000]).all())
   union=np.unique(np.concatenate(list(sets.values())));j=np.searchsorted(ends,union,side='right')-1;c=cells[j]
   addr=(c%2).astype('u8')*(1<<50)+offsets[c].astype('u8')*4096+(union-ends[j]).astype('u8')*132
   assert np.all(addr%4==0)
   pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);readbytes+=len(pages)*4096
   assert readbytes<=L['raw_page_bytes'];cache={}
   for page in map(int,pages):
    shard=page>>38;local=page&((1<<38)-1);assert shard in (0,1)
    raw[shard].seek(local*4096);buf=raw[shard].read(4096);assert len(buf)==4096;cache[page]=buf
   records=np.empty(len(union),dt);blob=records.view('u1').reshape(-1,132)
   for n,address in enumerate(map(int,addr)):
    page,off=divmod(address,4096);first=min(132,4096-off)
    blob[n,:first]=np.frombuffer(cache[page],'u1',first,off)
    if first<132:blob[n,first:]=np.frombuffer(cache[page+1],'u1',132-first)
   ids=records['id'];assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids)
   queries.seek(8+qi*128);q=np.frombuffer(queries.read(128),'u1').astype('i4')
   diff=records['v'].astype('i4')-q;dist=(diff*diff).sum(1,dtype='i8')
   gt.seek(8+qi*400);truth=np.fromfile(gt,'<u4',100);assert len(truth)==100
   for k in KS:
    where=np.searchsorted(union,sets[k]);assert np.array_equal(union[where],sets[k])
    top=where[np.lexsort((ids[where],dist[where]))[:10]]
    pg=np.unique(np.r_[addr[where]//4096,(addr[where]+131)//4096])
    sim=simulate([{int(x):4096 for x in pg}],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32)
    assert sim['senses']==len(pg)
    result=dict(qid=qi,R=k,N=int(ends[-1]),nested_candidate_sets=nested,hits=int(np.isin(ids[top],truth[:10]).sum()),raw_pages=len(pg),hbf_service_us=sim['service_us'],positions_sha256=ah(sets[k]),top10_ids=ids[top].tolist(),top10_distances=dist[top].tolist())
    p=D/'arms'/f'q{qi}_r{k}.npz'
    with p.open('xb') as f:
     np.savez(f,pages=pg,top10_ids=ids[top],top10_distances=dist[top]);f.flush();os.fsync(f.fileno())
    result['artifact_sha256']=sha(p);rows.append(result)
   for p,h in bindings.items():assert sha(p)==h
   del cache,records,blob,diff,dist
   with (D/'rows.jsonl').open('a') as f:f.write(json.dumps(dict(qid=qi,input_sha256=bindings))+'\n');f.flush();os.fsync(f.fileno())
   assert sum(p.stat().st_size for p in D.rglob('*') if p.is_file())<=L['output_bytes']
   print('AUDITED',qi,flush=True)
 finally:
  for f in raw+[gt,queries]:f.close()
 check();assert len(rows)==3*len(qids)
 save(D/'complete.json',dict(complete=True,freeze_sha256=fh,query_ids=qids,rows=rows,raw_page_read_bytes=readbytes,elapsed_seconds=time.monotonic()-start,scope='Actual raw rerank quality, modeled cold HBF service; no policy tuning or physical HBF measurement'))
if __name__=='__main__':main()
