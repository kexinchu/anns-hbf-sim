from pathlib import Path
s=Path('selector_control.py').read_text().split("ref,_=run(q,'cublas')")[0]
s=s.replace("exec(Path('bench.py').read_text().split(\"if __name__=='__main__':\")[0])", "exec(Path('bench.py').read_text().split(\"if __name__=='__main__':\")[0].replace('./libcutlass_topk.so','./libcutlass_select_topk.so'))")
exec(s)
s=Path('bench.py').read_text();s=s[s.index('def run_cut('):s.index('def quality(')]
s=s.replace(';marks=[];wall=', ';sb=1024 if not fuse else bn;marks=[];wall=').replace('tiles=(S+bn-1)//bn','tiles=(S+sb-1)//sb').replace('cl.select_launch(bn,snt','cl.select_launch(sb,snt')
exec(s)
bestbn=json.load(open('selector_control.json'))['bestbn'];ref,_=functions[bestbn](q,'cublas');tuning=[];best={};results=[]
for fuse in (False,True):
 for cfg in range(len(configs)):
  ans,r=run_cut(cfg,fuse);qr=quality(ans,ref);tt=[]
  for rep in range(2):_,r=run_cut(cfg,fuse);tt.append(r['wall_ms'])
  tuning.append(dict(cfg=cfg,fuse=fuse,wall_ms=tt,quality=qr));print('tune',cfg,fuse,tt,flush=True)
 best[fuse]=min([r for r in tuning if r['fuse']==fuse],key=lambda r:np.mean(r['wall_ms']))['cfg']
ans,_=run_cut(best[False],False,True);quality(ans,ref);print('best',best,flush=True)
jobs=['cublas_best','cublas_best_split','cut_exact','cut_padded','cut_fused']
for refresh in (False,True):
 for rep in range(3):
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas_best':ans,r=functions[bestbn](q,'cublas',refresh)
   elif job=='cublas_best_split':ans,r=split_functions[bestbn](q,'cublas',refresh)
   else:ans,r=run_cut(best[job=='cut_fused'],job=='cut_fused',job=='cut_padded',refresh)
   r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));results.append(r);np.save('final_answers_'+job+'.npy',ans);print('result',job,refresh,rep,r['wall_ms'],flush=True)
  Path('results_final.json').write_text(json.dumps(dict(rows=results,tuning=tuning,best=best,bestbn=bestbn,scope='Strong FP32 CUTLASS streamed epilogue; materialized scores selected with1024 columns; paired strong cuBLAS selector1024. Fused selection limited to its GEMM tile columns.'),indent=2))
print('COMPLETE',flush=True)
