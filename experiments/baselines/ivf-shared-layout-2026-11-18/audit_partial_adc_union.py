"""SOURCE ONLY independent remote CPU union-raw audit. Explicit root freeze required.
Input records are a frozen normalized index of the actual nine-arm GPU NPZs;
normalization does not generate candidates. No GPU imports or experiments locally.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,hashlib,json,socket,struct,time,resource
from pathlib import Path
import numpy as np
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate')
ARMS=[(d,k) for d in (4,6,8) for k in (20000,50000,100000)]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
def page_masks(addresses):
 sectors=np.unique((addresses[:,None]//64+np.arange(3,dtype='u8')).ravel())
 pages,starts=np.unique(sectors//64,return_index=True)
 masks=np.bitwise_or.reduceat(np.left_shift(np.uint64(1),sectors%64),starts)
 assert int(sum(int(x).bit_count() for x in masks))==len(sectors)
 return pages,masks,len(sectors)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--freeze',type=Path,required=True);a=ap.parse_args()
 assert socket.gethostname()=='kexin-server'
 F=load(a.freeze);fh=sha(a.freeze);assert F['authorized_cpu_audit'] is True
 L=F['limits'];assert L['cpu_threads']==1 and L['wall_seconds']==1800 and L['memory_bytes']==16*1024**3
 resource.setrlimit(resource.RLIMIT_AS,(L['memory_bytes'],L['memory_bytes']))
 start=time.monotonic()
 def deadline():assert time.monotonic()-start<L['wall_seconds']
 bindings=dict(F['input_sha256']);bindings[str(Path(__file__).resolve())]=F['source_sha256']
 required={str(R/'legacy_simulate.py'),str(B/'imi-layout.npz'),str(B/'query.bin'),str(B/'gt.bin'),F['gpu_complete_path'],F['gpu_terminal_path'],F['membership_path'],F['old_audit_path'],F['routes_path']}
 gp=Path(F['gpu_complete_path']).parent
 required.update(str(gp/n) for n in ('manifest.json','rows.jsonl','legacy_parity.json'))
 assert required<=set(bindings) and bindings[str(R/'legacy_simulate.py')]=='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
 assert str(B/'base.bin') in F['input_stats']
 for p,h in bindings.items():assert sha(p)==h
 for p,s in F['input_stats'].items():assert stat(p)==s
 complete=load(F['gpu_complete_path']);terminal=load(F['gpu_terminal_path'])
 assert complete['complete'] and terminal['complete'] and terminal['returncode']==0
 assert terminal['reason'] is None
 assert terminal['complete_sha256']==sha(F['gpu_complete_path']) and terminal['freeze_sha256']==complete['freeze_sha256']
 membership=load(F['membership_path']);qids=membership['uniform_query_ids'];assert len(qids)==len(set(qids))==64
 gpudir=Path(F['gpu_complete_path']).parent;manifest=load(gpudir/'manifest.json')
 assert manifest['query_ids']==qids and manifest['freeze_sha256']==complete['freeze_sha256']
 assert sha(gpudir/'rows.jsonl')==complete['rows_sha256']
 gpurows=[json.loads(x) for x in (gpudir/'rows.jsonl').read_text().splitlines()]
 assert len(gpurows)==1728 and complete['rows']==1728 and complete['query_units']==64
 lookup={};records_index=[]
 for qi in qids:
  for d,k in ARMS:
   group=[r for r in gpurows if (r['qid'],r['depth'],r['r'])==(qi,d,k)]
   assert len(group)==3 and {r['repeat'] for r in group}=={0,1,2}
   assert len({r['positions_sha256'] for r in group})==1
   path=gpudir/f'q{qi}_d{d}_r{k}.npz'
   rec=dict(qid=qi,depth=d,R=k,path=str(path),sha256=sha(path),positions_sha256=group[0]['positions_sha256'])
   lookup[qi,d,k]=rec;records_index.append(rec)
 assert len(lookup)==576
 prior=load(F['old_audit_path']);old=prior[F['old_audit_key']]['rows'];oldby={q:[r for r in old if r['qid']==q] for q in qids}
 assert all(len(x)==3 for x in oldby.values())
 layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets']
 routes=np.load(F['routes_path']);assert np.array_equal(routes['query_ids'],np.arange(2000))
 rawpaths=list(map(Path,F['raw_paths']));assert len(rawpaths)==2 and all(str(p) in F['input_stats'] for p in rawpaths)
 from legacy_simulate import simulate
 D=Path(F['output']);assert not D.exists();D.mkdir();(D/'arms').mkdir()
 raw=[p.open('rb') for p in rawpaths];allrows=[];readbytes=0
 dt=np.dtype([('id','<u4'),('v','u1',128)])
 try:
  with (B/'query.bin').open('rb') as queries,(B/'gt.bin').open('rb') as gt,(B/'base.bin').open('rb') as base:
   assert struct.unpack('<II',queries.read(8))==(10000,128)
   assert struct.unpack('<II',gt.read(8))==(10000,100)
   assert struct.unpack('<II',base.read(8))==(1000000000,128)
   for qi in qids:
    deadline();cells=routes['probes'][qi];ends=np.r_[0,np.cumsum(counts[cells])];sets={}
    for d,k in ARMS:
     rec=lookup[qi,d,k];assert sha(rec['path'])==rec['sha256'];z=np.load(rec['path'])
     assert int(z['query_id'])==qi and int(z['depth'])==d and int(z['r'])==k
     pos=z['positions'];assert pos.dtype==np.dtype('i4') and pos.shape==(k,) and np.all(np.diff(pos)>0)
     assert pos[0]>=0 and pos[-1]<ends[-1] and ah(pos)==rec['positions_sha256']
     assert np.array_equal(z['cells'],cells) and np.array_equal(z['ends'],ends)
     sets[d,k]=pos.copy()
    for d in (4,6,8):
     assert np.isin(sets[d,20000],sets[d,50000]).all() and np.isin(sets[d,50000],sets[d,100000]).all()
    union=np.unique(np.concatenate([sets[d,100000] for d in (4,6,8)]))
    j=np.searchsorted(ends,union,side='right')-1;c=cells[j]
    addr=(c%2).astype('u8')*(1<<50)+offsets[c].astype('u8')*4096+(union-ends[j]).astype('u8')*132
    assert np.all(addr%4==0)
    pages=np.unique(np.r_[addr//4096,(addr+131)//4096]);readbytes+=len(pages)*4096
    assert readbytes<=L['raw_page_bytes'];cache={}
    for page in map(int,pages):
     shard=page>>38;local=page&((1<<38)-1);assert shard in (0,1)
     raw[shard].seek(local*4096);payload=raw[shard].read(4096);assert len(payload)==4096;cache[page]=payload
    records=np.empty(len(union),dt);blob=records.view('u1').reshape(-1,132)
    for n,address in enumerate(map(int,addr)):
     page,off=divmod(address,4096);first=min(132,4096-off)
     blob[n,:first]=np.frombuffer(cache[page],'u1',first,off)
     if first<132:blob[n,first:]=np.frombuffer(cache[page+1],'u1',132-first)
    ids=records['id'];assert np.all(ids<1000000000) and len(np.unique(ids))==len(ids)
    queries.seek(8+qi*128);q=np.frombuffer(queries.read(128),'u1').astype('i4');assert len(q)==128
    delta=records['v'].astype('i4')-q;dist=(delta*delta).sum(1,dtype='i8')
    gt.seek(8+qi*400);truth=np.fromfile(gt,'<u4',100);assert len(truth)==100
    base.seek(8+int(truth[9])*128);v=np.frombuffer(base.read(128),'u1').astype('i4');assert len(v)==128
    tau=int(((v-q)**2).sum(dtype='i8'))
    for d,k in ARMS:
     where=np.searchsorted(union,sets[d,k]);assert np.array_equal(union[where],sets[d,k])
     top=where[np.lexsort((ids[where],dist[where]))[:10]]
     pg,masks,nsector=page_masks(addr[where]);sim=simulate([{int(x):4096 for x in pg}],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32)
     assert sim['senses']==len(pg)
     result=dict(qid=qi,depth=d,R=k,N=int(ends[-1]),strict_recall=float(np.isin(ids[top],truth[:10]).mean()),distance_recall=float(np.mean(dist[top]<=tau)),raw_pages=len(pg),sector_count=nsector,senses=sim['senses'],hbf_service_us=sim['service_us'],resource_lb_us=sim['lb_us'],max_bank_pages=sim['max_bank'],positions_sha256=ah(sets[d,k]),top10_ids=ids[top].tolist(),top10_distances=dist[top].tolist())
     if (d,k)==(8,50000):
      for oldrow in oldby[qi]:
       assert result['positions_sha256']==oldrow['positions_sha256']
       for key in ('strict_recall','distance_recall','raw_pages','hbf_service_us'):assert result[key]==oldrow[key]
     path=D/'arms'/f'q{qi}_d{d}_r{k}.npz'
     np.savez(path,pages=pg,masks=masks,top10_ids=ids[top],top10_distances=dist[top],positions_sha256=result['positions_sha256'])
     with path.open('rb') as f:os.fsync(f.fileno())
     result['artifact_sha256']=sha(path);allrows.append(result)
    del cache,records,blob,delta,dist
    assert sum(p.stat().st_size for p in D.rglob('*') if p.is_file())<=L['output_bytes']
    print('AUDITED',qi,flush=True)
 finally:
  for f in raw:f.close()
 summary={}
 for d,k in ARMS:
  rows=[r for r in allrows if (r['depth'],r['R'])==(d,k)];assert len(rows)==64
  rec=np.asarray([r['strict_recall'] for r in rows]);mean=float(rec.mean());frac=float(np.mean(rec>=.9))
  summary[f'd{d}_r{k}']=dict(mean_strict_recall=mean,fraction_ge09=frac,sample_joint_gate=mean>=.95 and frac>=.9,mean_distance_recall=float(np.mean([r['distance_recall'] for r in rows])),mean_hbf_service_us=float(np.mean([r['hbf_service_us'] for r in rows])),mean_pages=float(np.mean([r['raw_pages'] for r in rows])))
 for p,h in bindings.items():assert sha(p)==h
 for p,s in F['input_stats'].items():assert stat(p)==s
 for rec in records_index:assert sha(rec['path'])==rec['sha256']
 assert sha(a.freeze)==fh;deadline()
 save(D/'complete.json',dict(complete=True,freeze_sha256=fh,source_sha256=sha(__file__),rows=allrows,summary=summary,union_raw_page_read_bytes=readbytes,elapsed_seconds=time.monotonic()-start,old8d50k_all64_three_pass_parity=True,scope='64 exposed development queries; actual candidate integerL2/raw originalID ties; fixed cold full4KB legacy HBF model, not hardware/E2E or newqualification'))
if __name__=='__main__':main()
