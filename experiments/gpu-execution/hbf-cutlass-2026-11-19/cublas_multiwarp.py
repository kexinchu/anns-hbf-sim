from pathlib import Path
s=Path('bench_final.py').read_text().split('bestbn=json.load')[0];exec(s)
bn=1024;n=32;name='select_scores_mw1024'
code=block.replace('select_scores',name).replace('128',str(bn)).replace('v[4]',f'v[{n}]').replace('ix[4]',f'ix[{n}]').replace('j<4',f'j<{n}').replace('rr=blockIdx.y,','rr=blockIdx.y*4+threadIdx.x/32,').replace('if(w==0)for','for')
mm=cp.RawModule(code='#define INFINITY (1.0f/0.0f)\n'+code,options=('--std=c++17',));func[name]=mm.get_function(name)
for base,fname in [(original[original.index('def run('):],'run_mw'),(ss,'run_mw_split')]:
 code=base.replace('def run_split(',f'def {fname}(').replace('def run(',f'def {fname}(').replace('(S+127)//128','(S+1023)//1024').replace('(g,m,(n+127)//128),(32,)','(g,(m+3)//4,(n+1023)//1024),(128,)').replace("func['select_scores']",f"func['{name}']")
 exec(code)
ref,_=functions[1024](q,'cublas');best=json.load(open('results_final.json'))['best'];rr=[]
for fn in [run_mw,run_mw_split]:ans,r=fn(q,'cublas');quality(ans,ref)
for refresh in (False,True):
 for rep in range(5):
  jobs=['cublas_singlewarp','cublas_multiwarp','cublas_multiwarp_split','cut_exact','cut_fused']
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas_singlewarp':ans,r=functions[1024](q,'cublas',refresh)
   elif job=='cublas_multiwarp':ans,r=run_mw(q,'cublas',refresh)
   elif job=='cublas_multiwarp_split':ans,r=run_mw_split(q,'cublas',refresh)
   else:ans,r=run_cut(best['true' if job=='cut_fused' else 'false'],job=='cut_fused',False,refresh)
   r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));rr.append(r);print(job,refresh,r['wall_ms'],flush=True)
  Path('multiwarp_control.json').write_text(json.dumps(dict(rows=rr,scope='Final paired control: four query warps per top-k CTA vs one; CUTLASS matched1024 selection and fused stream epilogue'),indent=2))
