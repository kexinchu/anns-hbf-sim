from pathlib import Path
s=Path('selector_control.py').read_text().split("ref,_=run(q,'cublas')")[0]
s=s.replace("exec(Path('bench.py').read_text().split(\"if __name__=='__main__':\")[0])", "exec(Path('bench.py').read_text().split(\"if __name__=='__main__':\")[0].replace('./libcutlass_topk.so','./libcutlass_stream_topk.so'))")
exec(s)
bestbn=json.load(open('selector_control.json'))['bestbn'];ref,_=functions[bestbn](q,'cublas');tuning=[];best={};results=[]
for fuse in (False,True):
 for cfg in range(len(configs)):
  ans,r=run_cut(cfg,fuse);qr=quality(ans,ref);tt=[]
  for rep in range(2):_,r=run_cut(cfg,fuse);tt.append(r['wall_ms'])
  tuning.append(dict(cfg=cfg,fuse=fuse,wall_ms=tt,quality=qr));print('tune',cfg,fuse,tt,flush=True)
 best[fuse]=min([r for r in tuning if r['fuse']==fuse],key=lambda r:np.mean(r['wall_ms']))['cfg']
ans,_=run_cut(best[False],False,True);quality(ans,ref);print('best',best,'cuBLAS BN',bestbn,flush=True)
jobs=['cublas_best','cublas_best_split','stream_exact','stream_padded','stream_fused','stream_same_mainloop_unfused']
for refresh in (False,True):
 for rep in range(3):
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas_best':ans,r=functions[bestbn](q,'cublas',refresh)
   elif job=='cublas_best_split':ans,r=split_functions[bestbn](q,'cublas',refresh)
   else:
    cfg=best[True] if job in ['stream_fused','stream_same_mainloop_unfused'] else best[False]
    ans,r=run_cut(cfg,job=='stream_fused',job=='stream_padded',refresh)
   r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));results.append(r);np.save('answers_'+job+'.npy',ans);print('result',job,refresh,rep,r['wall_ms'],flush=True)
  Path('results_stream.json').write_text(json.dumps(dict(rows=results,tuning=tuning,best=best,bestbn=bestbn,scope='CUTLASS FP32 streamed16-row epilogue against selector-tuned cuBLAS; same source data, memory and quality'),indent=2))
print('COMPLETE',flush=True)
