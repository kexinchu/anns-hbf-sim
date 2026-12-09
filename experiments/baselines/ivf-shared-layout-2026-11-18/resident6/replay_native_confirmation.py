"""Complete-only HBF replay of frozen native confirmation addresses; CPU only."""
import socket,os
assert socket.gethostname()=='kexin-server'
os.environ['OPENBLAS_NUM_THREADS']='1'
import pathlib,json,hashlib,numpy as np,argparse,multiprocessing,time
from legacy_simulate import simulate
ROOT=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18');R=ROOT/'resident6/native_confirmation';MODEL_SHA=hashlib.sha256((ROOT/'legacy_simulate.py').read_bytes()).hexdigest()
PARAMS={'banks':256,'channels':16,'cbw':24000.,'slots':2,'outstanding':32};TR=(1.,2.72,12.)
def worker(task):
 model,qid,width,address_hash=task;cache=R/'hbf_replay_cache'/model/f'q{qid}.json';identity={'legacy_model_sha256':MODEL_SHA,'parameters':PARAMS,'sense_times_us':TR,'record_bytes':132,'raw_addresses_sha256':address_hash}
 # JSON normalizes tuples tolists; normalize identity beforecachecomparison.
 identity=json.loads(json.dumps(identity))
 if cache.exists():
  old=json.loads(cache.read_text())
  if old['identity']==identity:return old
 with np.load(R/model/f'q{qid}.npz') as z:addresses=z[f'r{width}_raw_addresses']
 assert hashlib.sha256(addresses.tobytes()).hexdigest()==address_hash;masks={}
 for address in map(int,addresses):
  left=132
  while left:
   page,off=divmod(address,4096);take=min(left,4096-off);mask=((1<<((off+take+63)//64))-1)^((1<<(off//64))-1);masks[page]=masks.get(page,0)|mask;address+=take;left-=take
 requests={p:m.bit_count()*64 for p,m in masks.items()};out={'identity':identity,'model':model,'qid':qid,'records':len(addresses),'pages':len(requests),'sector_bytes':sum(requests.values()),'full_bytes':len(requests)*4096,'timing':{}}
 for full in (0,1):
  for tr in TR:out['timing'][f'full{full}_tr{tr}']=simulate([requests],tr=tr,full=bool(full),**PARAMS)
 cache.parent.mkdir(exist_ok=True,parents=True);tmp=cache.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.replace(cache);return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert 1<=a.workers<=4
 summary=json.loads((R/'complete_summary.json').read_text());payload=(R/'results.json').read_bytes();assert hashlib.sha256(payload).hexdigest()==summary['input_sha256'];assert summary['audited_model_queries']==2048 and summary['freeze_sha256']=='bc32b5fb3066b3bc0843776c1494e8374b635b46676b2df535c79b7e96a335ad';d=json.loads(payload);ids=d['config']['query_ids'];assert len(d['rows'])==2048
 tasks=[]
 for row in d['rows']:
  for width,value in row['widths'].items():tasks.append((row['model'],row['qid'],int(width),value['raw_addresses_sha256']))
 assert len(tasks)==2048;t0=time.monotonic();rows=[]
 with multiprocessing.Pool(a.workers,maxtasksperchild=64) as pool:
  for result in pool.imap_unordered(worker,tasks,chunksize=1):
   rows.append(result)
   if len(rows)%64==0:print(json.dumps({'completed':len(rows),'total':len(tasks),'seconds':time.monotonic()-t0}),flush=True)
 keyed={(z['model'],z['qid']):z for z in rows};aggregate={};paired={}
 for tag in rows[0]['timing']:
  aggregate[tag]={}
  for model in ('pq8x4','pq8x6'):
   group=[keyed[model,q] for q in ids];v=np.array([z['timing'][tag]['service_us'] for z in group]);aggregate[tag][model]={'mean_service_us':float(v.mean()),'median_service_us':float(np.median(v)),'actual_across_query_p95_p99_us':np.quantile(v,[.95,.99]).tolist(),'mean_pages':float(np.mean([z['pages'] for z in group])),'mean_bytes':float(np.mean([z['timing'][tag]['bytes'] for z in group]))}
  delta=np.array([keyed['pq8x4',q]['timing'][tag]['service_us']-keyed['pq8x6',q]['timing'][tag]['service_us'] for q in ids]);rng=np.random.default_rng(20261118);boot=np.empty(5000)
  for j in range(5000):boot[j]=delta[rng.integers(0,len(ids),len(ids))].mean()
  paired[tag]={'six_byte_HBF_saving_mean_us':float(delta.mean()),'paired_bootstrap95_mean_saving_us':np.quantile(boot,[.025,.975]).tolist(),'six_byte_wins':int(np.count_nonzero(delta>0)),'ties':int(np.count_nonzero(delta==0))}
 out={'scope':'Frozen complete1024 nativecandidate traces, coldallready fixedlayout HBFservice model only. All132Brecordcrossings charged; full4096B/64Bsectoroutput variants. NoGPUrawruntime/E2E. Do notsplice earlierV6timings into thisboundedselector servingpath. Acrossqueryquantiles calculatedfromperqueryrows.','confirmation_input_sha256':summary['input_sha256'],'freeze_sha256':summary['freeze_sha256'],'legacy_model_sha256':MODEL_SHA,'workers':a.workers,'elapsed_seconds':time.monotonic()-t0,'aggregate':aggregate,'paired':paired,'rows':sorted(rows,key=lambda z:(z['model'],z['qid']))}
 tmp=R/'complete_hbf_replay.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(R/'complete_hbf_replay.json');print(json.dumps({'aggregate':aggregate,'paired':paired},indent=2),flush=True)
