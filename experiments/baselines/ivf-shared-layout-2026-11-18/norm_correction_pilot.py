"""Bounded norm-correction baseline screen; remote CPU, existing validation only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import socket,time,json,hashlib
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
ROOT=Path(__file__).resolve().parent;B=Path('/data/bigann1b-gate');D=ROOT/'resident6';O=D/'norm_correction';O.mkdir(exist_ok=True)
layout=np.load(B/'imi-layout.npz');counts,offsets=layout['counts'],layout['offsets'];centers=np.load(B/'imi-centers.npz')['centers'];book=np.load(B/'residual-filter-subcenters.npy').reshape(8,16,16)
assert hashlib.sha256(book.tobytes()).hexdigest()=='8b110e90f580c5ed238046889819c954b29102db98d0f12494103d1c7faef363'
routes=np.load(D/'validation2000_routes.npz');qids=[r['qid'] for r in json.load(open(D/'gpu_full_resident_qualified16_4b_r200000.json'))['rows']];assert len(qids)==16 and all(q<2000 for q in qids)
folders=[B/'imi-runs',Path('/home/kexin/bigann1b-imi-runs')];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)];dt=np.dtype([('id','<u4'),('v','u1',128)])
queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(10000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(10000,100));full={r['qid']:r for r in json.load(open(D/'full6_validation.json'))['queries']}
train=np.load(D/'training_ids.npy');assert len(train)==65536
config=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),qids=qids,training_sample_ids_sha256=hashlib.sha256(train.tobytes()).hexdigest(),training_usage='Inventory only; no fitting or coefficient selection',formula='ADC + alpha*(residual_norm_squared-reconstructed_residual_norm_squared)',alphas=[0,1,-1],widths=[20000,50000,200000],scope='Existing fixed16 validation only, full routed universe; hypothetical2B norm plane computed online from raw for quality screen; no full build/native timing/confirmation')
assert not (O/'results.json').exists();out=dict(config=config,rows=[])
def choose(s,k):
 k=min(k,len(s));v=np.partition(s,k-1)[k-1];return np.r_[np.flatnonzero(s<v),np.flatnonzero(s==v)[:k-np.count_nonzero(s<v)]]
def bf16(a):
 u=a.astype('f4').view('u4');return ((u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)).view('f4')
for qi in qids:
 t=time.monotonic();idx=np.flatnonzero(routes['query_ids']==qi);assert len(idx)==1;cells=routes['probes'][idx[0]];ends=np.r_[0,np.cumsum(counts[cells])];n=int(ends[-1]);q=queries[qi].astype('f4');scores=np.empty(n,'f4');delta=np.empty(n,'f4');exact=np.empty(n,'i8');ids=np.empty(n,'u4')
 for j,c0 in enumerate(cells):
  c=int(c0);num=int(counts[c]);center=np.r_[centers[0,c//1024],centers[1,c%1024]]
  with open(folders[c%2]/'cells.bin','rb') as f:f.seek(int(offsets[c])*4096);raw=np.fromfile(f,dt,count=num)
  with open(folders[c%2]/'residual-filter.bin','rb') as f:f.seek(int(starts[c%2][c//2])*4);codes=np.fromfile(f,'u1',count=num*4).reshape(num,4)
  sl=slice(ends[j],ends[j+1]);ids[sl]=raw['id'];r=raw['v'].astype('f4')-center;rn=np.square(r).sum(1);hn=np.zeros(num,'f4');s=np.zeros(num,'f4');table=np.square(book-(q-center).reshape(8,1,16)).sum(2)
  for sub in range(8):
   labels=(codes[:,sub//2]>>(4*(sub%2)))&15;s+=table[sub,labels];hn+=np.square(book[sub]).sum(1)[labels]
  scores[sl]=s;delta[sl]=rn-hn;diff=raw['v'].astype('i4')-q.astype('i4');exact[sl]=(diff*diff).sum(1,dtype='i8')
 corr=bf16(delta);assert np.isfinite(corr).all();models={}
 for label,adjustment in [('plain',0),('norm_exact',delta),('norm_bf16',corr),('minus_norm_diagnostic',-corr)]:
  ss=scores+adjustment;models[label]={}
  for width in config['widths']:
   chosen=choose(ss,width);top=chosen[np.lexsort((ids[chosen],exact[chosen]))[:10]];models[label][str(width)]=float(np.isin(ids[top],gt[qi,:10]).mean())
 assert models['plain']['50000']==full[qi]['models']['pq8x4']['50000'];assert models['plain']['200000']==full[qi]['weak_ceiling']['200000']['recall']
 near=np.isin(ids,gt[qi,:10]);row=dict(qid=qi,n=n,models=models,six_byte_reference=full[qi]['models']['pq8x6'],correction=dict(min=float(delta.min()),max=float(delta.max()),bf16_mean_abs_error=float(np.abs(corr-delta).mean()),bf16_max_abs_error=float(np.abs(corr-delta).max())),near_neighbors=dict(count=int(near.sum()),adc_mean_error=float((scores[near]-exact[near]).mean()),corrected_mean_error=float((scores[near]+delta[near]-exact[near]).mean()),adc_rmse=float(np.sqrt(np.square(scores[near]-exact[near]).mean())),corrected_rmse=float(np.sqrt(np.square(scores[near]+delta[near]-exact[near]).mean()))),seconds=time.monotonic()-t)
 out['rows'].append(row);(O/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps(row),flush=True)
out['aggregate']={m:{str(w):dict(mean=float(np.mean([r['models'][m][str(w)] for r in out['rows']])),fraction_ge09=float(np.mean([r['models'][m][str(w)]>=.9 for r in out['rows']]))) for w in config['widths']} for m in out['rows'][0]['models']};out['complete']=True;(O/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['aggregate']),flush=True)
