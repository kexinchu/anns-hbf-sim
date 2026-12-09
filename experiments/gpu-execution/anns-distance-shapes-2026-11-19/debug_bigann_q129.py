"""Narrow correctness reproduction using exact benchmark allocation/dispatch prefix."""
import os,sys,json,hashlib,time
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119')
source=(root/'bigann_bench.py').read_text();prefix=source.split(' stage_input(0);stream.synchronize()')[0]
assert prefix!=source
outdir=root/'debug_q129_v1';outdir.mkdir(exist_ok=False)
sys.argv=[str(root/'bigann_bench.py'),'--data',str(root/'bigann-data'),'--out',str(outdir),'--batches','1']
ns={'__file__':str(root/'bigann_bench.py'),'__name__':'debug_prefix'}
exec(compile(prefix,str(root/'bigann_bench.py'),'exec'),ns)
np=ns['np'];cp=ns['cp'];stream=ns['stream'];run=ns['run'];X=ns['X'];IDs=ns['IDs'];Q=ns['Q'];REF=ns['REFERENCE']
records=[]
def check(label,v,lo):
    answer,wall,_=run(v,lo,False)
    delta=np.asarray(X[lo]).astype('i4')-np.asarray(Q[lo]).astype('i4')
    dist=np.sum(delta*delta,axis=1,dtype='u8');keys=(dist<<np.uint64(32))|np.asarray(IDs[lo],dtype='u8')
    cpu=np.sort(keys)[:10]
    item=dict(label=label,variant=v,lo=lo,answer=answer[0].tolist(),old=REF[lo].tolist(),cpu=cpu.tolist(),
        gpu_old_equal=bool(np.array_equal(answer[0],REF[lo])),cpu_old_equal=bool(np.array_equal(cpu,REF[lo])),
        device_x_matches=bool(np.array_equal(cp.asnumpy(ns['dx'])[0],X[lo])),device_q_matches=bool(np.array_equal(cp.asnumpy(ns['dq'])[0],Q[lo])),device_ids_match=bool(np.array_equal(cp.asnumpy(ns['di'])[0],IDs[lo])))
    records.append(item);print(json.dumps(item),flush=True)
    (outdir/'diagnostics.json').write_text(json.dumps(dict(complete=False,records=records),indent=2))
for lo in (129,128,129):
    for v in ('fused256','warp','grouped_f32','batched_f32','batched_f16'):check('isolated_then_alternating',v,lo)
# Capture/replay all variants exactly as the failed run did, without timing sweeps.
ns['stage_input'](128);stream.synchronize()
for v in ns['variants']:
    def all_gpu(v=v):ns['layout'](v);ns['distance'](v);ns['selection'](v)
    ns['graph_time'](all_gpu,n=1)
    ns['graph_time'](all_gpu,n=1,touch_l2=True)
    ns['layout'](v);stream.synchronize();ns['graph_time'](lambda:ns['distance'](v),n=1)
    ns['distance'](v);stream.synchronize();ns['graph_time'](lambda:ns['selection'](v),n=1)
for lo in (128,129):
    for v in ('fused256','grouped_f32','batched_f32','batched_f16'):
        check('after_graphs',v,lo)
        if lo==128:
            ans,_,_=run(v,lo,True);assert np.array_equal(ans[0],REF[lo]),'instrumented 128 mismatch'
result=dict(complete=True,records=records,source_sha256=hashlib.sha256(source.encode()).hexdigest(),scope='Narrow q128/q129 correctness only; benchmark prefix reused; no throughput experiment')
(outdir/'diagnostics.json').write_text(json.dumps(result,indent=2))
ns['blas'].close();ns['lib'].cublasDestroy_v2(ns['h16'])
