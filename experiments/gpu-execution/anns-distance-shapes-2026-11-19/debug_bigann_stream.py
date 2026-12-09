import os,sys,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
root=Path('/dev/shm/kec23008-anns-distance-shapes-20261119');source=(root/'bigann_bench.py').read_text();prefix=source.split(' stage_input(0);stream.synchronize()')[0]
out=root/'debug_stream_v2';out.mkdir(exist_ok=False)
sys.argv=[str(root/'bigann_bench.py'),'--data',str(root/'bigann-data'),'--out',str(out),'--batches','1']
g={'__file__':str(root/'bigann_bench.py'),'__name__':'debug_prefix'};exec(compile(prefix,str(root/'bigann_bench.py'),'exec'),g)
cp=g['cp'];np=g['np'];stream=g['stream'];facts=dict(after_prepare_current_stream=cp.cuda.get_current_stream().ptr,intended_stream=stream.ptr,blas_stream=g['blas'].stream.ptr,steps=[])
print(json.dumps(facts),flush=True)
for intervention in ('none','stream_use'):
    if intervention=='stream_use':stream.use()
    for lo in (128,129,128,129):
        for variant in ('fused256','grouped_f32','batched_f32','batched_f16'):
            before=cp.cuda.get_current_stream().ptr;ans,_,_=g['run'](variant,lo,False)
            same=bool(np.array_equal(ans,g['REFERENCE'][lo:lo+1]))
            rec=dict(intervention=intervention,lo=lo,variant=variant,current_stream=before,intended=stream.ptr,correct=same,answer=ans[0].tolist(),old=g['REFERENCE'][lo].tolist())
            facts['steps'].append(rec);print(json.dumps(rec),flush=True)
facts['source_sha256']=hashlib.sha256(source.encode()).hexdigest();facts['complete']=True
(out/'stream_diagnosis.json').write_text(json.dumps(facts,indent=2))
g['blas'].close();g['lib'].cublasDestroy_v2(g['h16'])
