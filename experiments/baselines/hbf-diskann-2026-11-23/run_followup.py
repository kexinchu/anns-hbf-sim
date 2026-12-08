import os,time,subprocess,json,csv,statistics
from pathlib import Path
import numpy as np
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',GUSTANN_CONTEXTS='4')
while 'FINAL_COMPLETE' not in Path('run_final.log').read_text():time.sleep(10)
gt=np.load('exact_l2_ids.npy')[512:4608]
rows=[]
index='/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index'
query='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'
for B in [64,128,256,512,1024,2048,4096]:
    out=f'pipeline4_B{B}'
    args=['./gustann_pipeline_driver',index,'laion256_pq',query,'512','4096','768',str(B),out]
    print('RUN',out,flush=True)
    with open(out+'.log','w') as f:subprocess.run(args,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    ids=np.fromfile(out+'.ids',dtype=np.int32).reshape(4096,10)
    rec=np.array([len(set(a)&set(b))/10 for a,b in zip(ids,gt)])
    ts=list(csv.DictReader(open(out+'.timing.csv')))
    row={'B':B,'contexts':4,'recall':float(rec.mean()),'wall4096_ms':statistics.mean(float(x['wall_ms']) for x in ts if int(x['rep'])>=0),'same_ids_C1':bool(np.array_equal(ids,np.fromfile(f'final_B{B}.ids',dtype=np.int32).reshape(4096,10)))}
    rows.append(row);print(row,flush=True)
    Path('pipeline_summary.json').write_text(json.dumps(rows,indent=2))
    assert rec.mean()>=.96
for C in [1,4]:
  for B in [64,4096]:
    out=f'profile_C{C}_B{B}'
    args=['/usr/local/bin/nsys','profile','--trace=cuda,osrt','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','-o',out,'./gustann_pipeline_driver',index,'laion256_pq',query,'512',str(B),'768',str(B),out]
    print('PROFILE',out,flush=True)
    with open(out+'.log','w') as f:subprocess.run(args,env=dict(env,GUSTANN_CONTEXTS=str(C),BANG_PROFILE='1'),stdout=f,stderr=subprocess.STDOUT,check=True)
    with open(out+'_stats.csv','w') as f:subprocess.run(['/usr/local/bin/nsys','stats','--report','cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum','--format','csv',out+'.nsys-rep'],stdout=f,stderr=subprocess.STDOUT,check=True)
print('FOLLOWUP_COMPLETE',flush=True)
