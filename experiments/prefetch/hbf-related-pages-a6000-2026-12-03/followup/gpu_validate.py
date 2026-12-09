"""Run actual closed-loop policy decisions with GPU scores; compare CPU traces.
This is correctness validation, not HBF performance measurement.
"""
import os,time,json,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
UUID='GPU-474505f8-4b3d-0ba7-65de-8014425baee0'
def guard():
 s=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 f=[r for r in s.splitlines() if r.split(',')[0].strip()==UUID and int(r.split(',')[1])!=os.getpid()]
 if f:raise RuntimeError('GPU is occupied')
guard();os.environ['CUDA_VISIBLE_DEVICES']=UUID
import cupy as cp
score=cp.RawKernel(r'''
extern "C" __global__ void score(const float*x,const float*q,float*out,int n){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;if(v>=n)return;
 float s=0;for(int j=l;j<200;j+=32)s+=x[v*200+j]*q[j];
 for(int o=16;o;o/=2)s+=__shfl_down_sync(0xffffffff,s,o);if(!l)out[v]=s;
}
''','score',options=('--fmad=false',))
calls=0;max_error=0.
def gpu_scores(vv,q):
 global calls,max_error
 x=np.asarray(base[vv]);dx=cp.asarray(x);dq=cp.asarray(q);out=cp.empty(len(vv),'f4')
 score(((len(vv)*32+127)//128,),(128,),(dx,dq,out,np.int32(len(vv))))
 actual=out.get();expected=np.einsum('ij,j->i',x,q,optimize=False)
 assert np.allclose(actual,expected,atol=3e-6,rtol=2e-5)
 max_error=max(max_error,float(np.max(np.abs(actual-expected))));calls+=1
 return actual
src=(P/'search.py').read_text().split("queries=np.load(QR/'test.npy')")[0]
src=src.replace("ss=np.einsum('ij,j->i',np.asarray(base[vv]),q,optimize=False)","ss=gpu_scores(vv,q)")
assert 'ss=gpu_scores(vv,q)' in src
exec(compile(src,str(P/'search.py'),'exec'),globals())
refs=[json.loads(l) for l in (P/'traces.jsonl').read_text().splitlines()]
queries=np.load(QR/'test.npy');rows=[]
for r in refs:
 if r['query'] not in [48,49]:continue
 guard();actual=search(queries[r['query']],r['width'],r['extra'],r['rule'])
 rows.append(dict(config=[r['width'],r['extra'],r['rule']],query=r['query'],
                  same_ids=actual['ids']==r['ids'],same_pages=[x['pages'] for x in actual['rounds']]==[x['pages'] for x in r['rounds']],
                  actual_ids=actual['ids'],expected_ids=r['ids']))
guard()
(P/'gpu_validation.json').write_text(json.dumps(dict(cases=rows,score_calls=calls,max_abs_score_error=max_error,
 actual_gpu_closed_loop=True,all_ids_match=all(r['same_ids'] for r in rows),all_page_sequences_match=all(r['same_pages'] for r in rows)),indent=2))
print('GPU_VALIDATION_DONE',len(rows),calls,flush=True)
