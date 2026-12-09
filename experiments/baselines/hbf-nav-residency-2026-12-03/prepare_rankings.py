import socket,os,struct,csv,json,hashlib,time
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02','REMOTE ONLY'
import numpy as np
P=Path(__file__).resolve().parent;R=P/'rankings';R.mkdir(exist_ok=True)
old=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24/b/results');N=10004480;paths={}
index_path=Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index')
with index_path.open('rb') as index_file:
 header=index_file.read(32)
_,_,index_n,index_d,entry=struct.unpack('<IIQQQ',header)
assert (index_n,index_d,entry)==(N,512,2175604)
source_timing=list(csv.DictReader(open(old/'coupled_path4096.timing.csv')))
assert len(source_timing)==1 and int(source_timing[0]['rep'])==0
source_offset=int(source_timing[0]['query_offset']);assert source_offset==512
train_timing=list(csv.DictReader(open(old/'train512.timing.csv')));assert all(int(x['query_offset'])==0 for x in train_timing)
for row in csv.DictReader(open(old/'train512.trace.csv')):
 if int(row['rep'])==0 and row['event']=='request_ready_enqueue':
  q=int(row['query']);assert 0<=q<512;paths.setdefault(q,[]).append(int(row['node']))
f=open(old/'coupled_path4096.expanded.bin','rb');records=0
while True:
 h=f.read(16)
 if not h:break
 assert len(h)==16
 rep,ctx,local_q,n=struct.unpack('<4i',h);q=local_q+source_offset;assert 0<=n<=100000
 b=f.read(4*n);assert len(b)==4*n;records+=1
 if rep==0 and 512<=q<4096:
  assert q not in paths;paths[q]=np.frombuffer(b,dtype='<i4').copy().tolist()
assert set(paths)==set(range(4096)),(len(paths),sorted(set(range(4096))-set(paths))[:10])
# The request trace omits the resident starter; expanded.bin includes it.
# Normalize by explicit source provenance, never by guessing from first IDs.
for q in range(512):
 assert entry not in paths[q],('request trace unexpectedly includes starter',q)
 paths[q]=[entry]+paths[q]
for q in range(512,4096):
 assert paths[q][0]==entry,('expanded trace missing starter',q)
assert all(p[0]==entry for p in paths.values())
lengths=np.array([len(paths[i]) for i in range(4096)],'i4');flat=np.concatenate([np.array(paths[i],'i4') for i in range(4096)]);assert flat.min()>=0 and flat.max()<N
assert all(len(p)==len(set(p)) for p in paths.values()),'Unexpected within-query revisit'
qid=np.repeat(np.arange(4096,dtype='i4'),lengths);freq=np.bincount(flat,minlength=N).astype('f8');positive=np.flatnonzero(freq);hot=positive[np.lexsort((positive,-freq[positive]))].astype('u4');hot.tofile(R/'frequency.u32')
np.savez_compressed(R/'train_paths.npz',ids=flat,query_ids=qid,lengths=lengths)
# Generic training batch-tail proxy. It is not a device critical-path model.
def evaluate(ids):
 cached=np.zeros(N,dtype=bool);cached[ids]=True
 misses=np.bincount(qid,weights=(~cached[flat]).astype('i4'),minlength=4096)
 return float(misses.reshape(-1,128).max(axis=1).sum()),float(misses.sum()),misses
rows=[]
for C in [16384,65536,262144,1048576]:
 current=hot[:C];best=current.copy();bcost,bmean,miss=evaluate(best);initial=[bcost,bmean];history=[]
 for it in range(8):
  cost,mean,miss=evaluate(current);history.append(dict(iteration=it,batch_max_miss_sum=cost,total_misses=mean))
  if (cost,mean)<(bcost,bmean):best=current.copy();bcost,bmean=cost,mean
  m=miss.reshape(-1,128);weights=(m==m.max(axis=1,keepdims=True)).astype('f8');weights/=weights.sum(axis=1,keepdims=True);weights=weights.ravel()
  score=np.bincount(flat,weights=weights[qid],minlength=N)+freq/128
  ix=np.flatnonzero(score);current=ix[np.lexsort((ix,-score[ix]))[:C]].astype('u4')
 cost,mean,_=evaluate(current)
 if (cost,mean)<(bcost,bmean):best=current.copy();bcost,bmean=cost,mean
 best.tofile(R/f'tail_C{C}.u32');hot[:C].tofile(R/f'hot_C{C}.u32')
 rows.append(dict(capacity=C,initial_frequency=initial,chosen_tail=[bcost,bmean],chosen_nodes=len(best),same_set=bool(np.array_equal(np.sort(best),np.sort(hot[:C]))),history=history))
# One-hop extension is the established strong fallback for ordinary page caching.
dt=np.dtype({'names':['raw','degree','edges'],'formats':[('f4',512),'u4',('u4',64)],'offsets':[0,2048,2052],'itemsize':2308})
g=np.memmap('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.bin',mode='r',dtype=dt,shape=(N,));score=freq.copy()
for off in range(0,len(positive),4096):
 ids=positive[off:off+4096];x=g[ids];mask=np.arange(64)[None,:]<x['degree'][:,None];w=np.broadcast_to((.1*freq[ids]/np.maximum(x['degree'],1))[:,None],mask.shape)[mask];np.add.at(score,x['edges'][mask],w)
ix=np.flatnonzero(score);rank=ix[np.lexsort((ix,-score[ix]))].astype('u4');rank.tofile(R/'frequency_onehop.u32')
meta=dict(query_identity_rule='train512 local+0; coupled_path4096 local+512 verified from timing.csv; retain actual source rows0:4096 only',artifact_status='corrected_local_query_offset',train_rows=[0,4096],validation_rows=[4096,4608],test_rows=[4608,8704],source_records=records,total_visits=len(flat),unique_visited=len(positive),path_length_range=[int(lengths.min()),int(lengths.max())],batch_size=128,objective='sum over training batches of maximum uncached hops; not HBF latency',single_query_negative_control='Equal-size adjacency, fixed paths, uniform miss cost: frequency minimizes total misses exactly',rows=rows,files={f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in R.glob('*.u32')})
meta.update(artifact_status='corrected_local_query_offset_and_initial_entry',paths_include_initial_entry=True,training_entry_node=int(entry),source_step0_provenance=[dict(rows=[0,512],source='train512.trace.csv',event='request_ready_enqueue',action='prepend verified resident starter absent from request events'),dict(rows=[512,4096],source='coupled_path4096.expanded.bin',action='verify existing starter; do not prepend')],entry_metadata=dict(path=str(index_path),header32_sha256=hashlib.sha256(header).hexdigest(),entry_offset_bytes=24),source_sha256={name:hashlib.file_digest((old/name).open('rb'),'sha256').hexdigest() for name in ['train512.trace.csv','train512.timing.csv','coupled_path4096.expanded.bin','coupled_path4096.timing.csv']},train_paths_sha256=hashlib.file_digest((R/'train_paths.npz').open('rb'),'sha256').hexdigest())
(R/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2),flush=True)
