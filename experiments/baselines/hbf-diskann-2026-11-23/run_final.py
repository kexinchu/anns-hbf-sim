import os,subprocess,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;os.chdir(p)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1')
idx='/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index'
query='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'
gt=np.load('exact_l2_ids.npy')
def run(args,name,extra=None):
 print('RUN',name,flush=True)
 with open(name+'.log','w') as f:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env|(extra or {}),check=True,timeout=1200)
def quality(name,start,n):
 a=np.fromfile(name+'.ids',np.int32).reshape(n,10)
 r=np.array([len(set(x)&set(y))/10 for x,y in zip(a,gt[start:start+n])])
 return {'recall':float(r.mean()),'lower_95_one_sided_normal':float(r.mean()-1.645*r.std(ddof=1)/np.sqrt(n))}
selected=None;records=[]
for L in [512,768,1024,1536,2048]:
 name=f'final_tune_L{L}'
 run(['./gustann_driver',idx,'laion256_pq',query,0,512,L,256,name],name)
 row={'L':L,**quality(name,0,512)};records.append(row);print(row,flush=True)
 json.dump(records,open('final_tune.json','w'),indent=2)
 if row['lower_95_one_sided_normal']>=0.96:selected=L;break
if selected is None:raise RuntimeError('No quality-qualified configuration')
json.dump({'L':selected,'target_recall':0.96,'tune_range':[0,512],'test_range':[512,4608],
           'pq_bytes':256,'gpu':1,'graph':'laion_unique','query_kernels':'original GustANN',
           'minibatch_contexts':1,'threads':1},open('final_selected.json','w'),indent=2)
rows=[]
for B in [64,128,256,512,1024,2048,4096]:
 name=f'final_B{B}'
 run(['./gustann_driver',idx,'laion256_pq',query,512,4096,selected,B,name],name)
 row={'batch':B,**quality(name,512,4096)};rows.append(row);print(row,flush=True)
 json.dump(rows,open('final_test_quality.json','w'),indent=2)
 if row['recall']<0.96:raise RuntimeError('Independent test misses fixed recall target; timings not qualified')
 # Trace executable was linked BEFORE the unvalidated termination change;
 # same original query kernels, only parent/page recording adapters.
 trace=f'final_trace_B{B}'
 run(['./gustann_driver_trace',idx,'laion256_pq',query,512,4096,selected,B,trace],trace,
     {'GUSTANN_TRACE':str(p/(trace+'.pages'))})
 assert np.array_equal(np.fromfile(name+'.ids',np.int32),np.fromfile(trace+'.ids',np.int32)), 'Trace changes output'
print('FINAL_COMPLETE',flush=True)
