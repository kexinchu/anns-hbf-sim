from pathlib import Path
src=Path('bench.py').read_text().split("if __name__=='__main__':")[0]
src=src.replace('./libcutlass_topk.so','./libcutlass_tensor_topk.so')
exec(src)
configs[4]=(32,128,32,64)
ref,r=run(q,'cublas');tuning=[];best={};results=[]
for fuse in (False,True):
 for cfg in range(len(configs)):
  ans,r=run_cut(cfg,fuse);qr=quality(ans,ref);tt=[]
  for rep in range(2):_,r=run_cut(cfg,fuse);tt.append(r['wall_ms'])
  tuning.append(dict(cfg=cfg,fuse=fuse,wall_ms=tt,quality=qr));print('tune',cfg,fuse,tt,flush=True)
 best[fuse]=min([r for r in tuning if r['fuse']==fuse],key=lambda r:np.mean(r['wall_ms']))['cfg']
Path('tuning_tensor.json').write_text(json.dumps(dict(tuning=tuning,best=best),indent=2));print('best',best,flush=True)
ans,_=run_cut(best[False],False,True);quality(ans,ref)
jobs=['cublas','tensor_exact','tensor_padded','tensor_fused','tensor_same_mainloop_unfused']
for refresh in (False,True):
 for rep in range(3):
  for job in (jobs if rep%2==0 else jobs[::-1]):
   if job=='cublas':ans,r=run(q,'cublas',refresh)
   else:
    cfg=best[True] if job in ['tensor_fused','tensor_same_mainloop_unfused'] else best[False]
    ans,r=run_cut(cfg,job=='tensor_fused',job=='tensor_padded',refresh)
    r['tile_fma_equivalent_flops']=r.pop('tile_fma_flops')*208/200
   r.update(job=job,repeat=rep,refresh=refresh,**quality(ans,ref));results.append(r);np.save('answers_'+job+'.npy',ans);print('result',job,refresh,rep,r['wall_ms'],flush=True)
  Path('results_tensor.json').write_text(json.dumps(dict(rows=results,tuning=tuning,best=best,scope='Separate CUTLASS 3xTF32 Tensor Core control; FP32 storage/accumulation and same recall/memory, not IEEE FP32 SIMT arithmetic; useful FLOPs do not count triple tensor operations'),indent=2))
print('COMPLETE',flush=True)
