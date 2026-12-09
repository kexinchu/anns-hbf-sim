"""Remote-only runner. HBF service is modeled, never reported as measured."""
import os,time,json,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
query='/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin'
base='/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',BANG_THREADS='8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='1')
def run(args,name,extra=None):
    e=env| (extra or {})
    print('RUN',name,args,flush=True)
    with open(name+'.log','w') as f: subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,env=e,check=True)
def recall(name,start,n):
    pred=np.fromfile(name+'.ids',dtype=np.uint64).reshape(n,10)
    truth=np.load('exact_l2_ids.npy')[start:start+n]
    return float(np.mean([len(set(a)&set(b))/10 for a,b in zip(pred,truth)]))
while True:
    available=[]
    for log,graph,gpu in [('build.log','laion_vamana',1),('build_default.log','laion_vamana_default',0)]:
        if Path(log).exists() and 'SAVED' in Path(log).read_text():available.append((log,graph,gpu))
    if available:break
    time.sleep(10)
log,graph,gpu=available[0]
env['CUDA_VISIBLE_DEVICES']=str(gpu)
json.dump({'log':log,'graph':graph,'gpu':gpu,'selection':'first completed build; recall qualification still required'},open('index_selection.json','w'),indent=2)
run(['./pack_graph',base,graph,'laion'],'pack')
expected=8+10004480*64
while not Path('laion_pq_compressed.bin').exists() or Path('laion_pq_compressed.bin').stat().st_size!=expected:time.sleep(5)
if not Path('exact_l2_ids.npy').exists():raise RuntimeError('GT missing')
records=[];chosen=None
for L in [64,128,256,512]:
    name=f'bang_tune_L{L}'
    run(['./bang_driver_config','laion',query,256,256,L,256,name],name)
    r=recall(name,256,256);records.append({'L':L,'recall':r});print('RECALL',records[-1],flush=True)
    json.dump(records,open('bang_tune.json','w'),indent=2)
    if r>=0.96:chosen=L;break
if chosen is None:raise RuntimeError('No BANG L <=512 meets tune recall 0.96; do not claim matched recall')
json.dump({'L':chosen,'target_recall':0.96,'test_offset':512,'n_test':4096,'gpu':gpu,'host_threads':8},open('selected.json','w'),indent=2)
test=[]
for B in [64,128,256,512,1024,2048,4096]:
    name=f'bang_test_B{B}'
    run(['./bang_driver_config','laion',query,512,4096,chosen,B,name],name)
    r=recall(name,512,4096);test.append({'batch':B,'recall':r});json.dump(test,open('bang_test_recall.json','w'),indent=2)
    print('TEST',test[-1],flush=True)
run(['./bang_driver_trace','laion',query,512,4096,chosen,4096,'bang_trace'],'bang_trace',{'BANG_TRACE':str(ROOT/'bang_parents.bin')})
assert np.array_equal(np.fromfile('bang_trace.ids',dtype=np.uint64),np.fromfile('bang_test_B4096.ids',dtype=np.uint64)), 'trace changes output'
print('BANG_COMPLETE',flush=True)
