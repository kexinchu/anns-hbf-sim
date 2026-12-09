import os,time,json,subprocess
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent;os.chdir(p)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
def run(args,name,extra=None):
    print('RUN',name,flush=True)
    with open(name+'.log','w') as f:subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=env|(extra or {}),check=True)
while True:
    text=Path('run_graph.log').read_text()
    if 'BANG_COMPLETE' in text or ('Traceback' in text and Path('laion_disk.bin').exists()):break
    time.sleep(10)
run(['/home/kec23008/miniconda3/envs/gpu-anns/bin/python','materialize_pages.py'],'materialize')
env['CUDA_VISIBLE_DEVICES']=str(json.loads(Path('index_selection.json').read_text())['gpu'])
index='/dev/shm/hbf-diskann-kec23008-20261123/laion_disk.index'
query='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin';gt=np.load('exact_l2_ids.npy')
def recall(name,start,n):
    pred=np.fromfile(name+'.ids',np.int32).reshape(n,10)
    return float(np.mean([len(set(a)&set(b))/10 for a,b in zip(pred,gt[start:start+n])]))
records=[];chosen=None
for L in [64,128,256,512]:
    name=f'gustann_tune_L{L}'
    run(['./gustann_driver',index,'laion_pq',query,256,256,L,256,name],name)
    r=recall(name,256,256);records.append({'L':L,'recall':r});json.dump(records,open('gustann_tune.json','w'),indent=2)
    if r>=0.96:chosen=L;break
if chosen is None:raise RuntimeError('GustANN did not meet tune recall 0.96; no matched-quality speed claim')
json.dump({'L':chosen,'target_recall':0.96,'test_offset':512,'n_test':4096,'threads':1,'contexts_per_thread':1,'extra_nav_graph':False},open('gustann_selected.json','w'),indent=2)
test=[]
for B in [64,128,256,512,1024,2048,4096]:
    name=f'gustann_test_B{B}'
    run(['./gustann_driver',index,'laion_pq',query,512,4096,chosen,B,name],name)
    r=recall(name,512,4096);test.append({'batch':B,'recall':r});json.dump(test,open('gustann_test_recall.json','w'),indent=2);print(test[-1],flush=True)
    trace=f'gustann_trace_B{B}'
    run(['./gustann_driver_trace',index,'laion_pq',query,512,4096,chosen,B,trace],trace,{'GUSTANN_TRACE':str(p/(trace+'.pages'))})
    assert np.array_equal(np.fromfile(name+'.ids',np.int32),np.fromfile(trace+'.ids',np.int32)), 'Trace alters IDs'
print('GUSTANN_COMPLETE',flush=True)
