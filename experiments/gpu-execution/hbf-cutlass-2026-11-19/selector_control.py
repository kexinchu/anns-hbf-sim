from pathlib import Path
exec(Path('bench.py').read_text().split("if __name__=='__main__':")[0])
k=P.joinpath('kernels.cu').read_text();block=k[k.index('extern "C" __global__ void select_scores'):k.index('// True SIMT')]
functions={128:run};split_functions={128:run_split}
for bn in [256,512,1024]:
 n=bn//32;name='select_scores'+str(bn)
 code=block.replace('select_scores',name).replace('128',str(bn)).replace('v[4]',f'v[{n}]').replace('ix[4]',f'ix[{n}]').replace('j<4',f'j<{n}')
 mm=cp.RawModule(code='#define INFINITY (1.0f/0.0f)\n'+code,options=('--std=c++17',));func[name]=mm.get_function(name)
 for base,fname,dest in [(original[original.index('def run('):],f'run_b{bn}',functions),(ss,f'run_split_b{bn}',split_functions)]:
  code=base.replace('def run_split(',f'def {fname}(').replace('def run(',f'def {fname}(')
  code=code.replace('(S+127)//128',f'(S+{bn-1})//{bn}').replace('(n+127)//128',f'(n+{bn-1})//{bn}').replace("func['select_scores']",f"func['{name}']")
  exec(code);dest[bn]=globals()[fname]
ref,_=run(q,'cublas');tune=[]
for bn,fn in functions.items():
 ans,r=fn(q,'cublas');quality(ans,ref);tt=[]
 for rep in range(2):_,r=fn(q,'cublas');tt.append(r['wall_ms'])
 tune.append(dict(bn=bn,wall_ms=tt));print('tune',bn,tt,flush=True)
bestbn=min(tune,key=lambda r:np.mean(r['wall_ms']))['bn'];bestcfg=json.load(open('tuning.json'))['best'];rr=[]
print('chosen',bestbn,flush=True)
for refresh in (False,True):
 for rep in range(3):
  jobs=['cublas_best','cublas_best_split','cut_exact','cut_fused']
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas_best':ans,r=functions[bestbn](q,'cublas',refresh)
   elif job=='cublas_best_split':ans,r=split_functions[bestbn](q,'cublas',refresh)
   else:ans,r=run_cut(bestcfg['true' if job=='cut_fused' else 'false'],job=='cut_fused',False,refresh)
   r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));rr.append(r);print(job,refresh,r['wall_ms'],flush=True)
  Path('selector_control.json').write_text(json.dumps(dict(rows=rr,tuning=tune,bestbn=bestbn,scope='Strong cuBLAS selector granularity control, same data/index/quality/budget'),indent=2))
