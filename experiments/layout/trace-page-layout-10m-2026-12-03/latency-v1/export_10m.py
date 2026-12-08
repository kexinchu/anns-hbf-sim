"""Calibration-only parameter selection, frozen heldout subset, exact trace check."""
import json,time,sys,shutil,hashlib
import numpy as np
from trace_io import P,Exporter,read_trace
sys.path.insert(0,str(P.parent));from runner import Engine,summary

def main():
 small=json.loads((P/'small/validation.json').read_text());assert small['pass_']
 assert shutil.disk_usage(P).free>10*1024**3
 out=P/'data';out.mkdir(exist_ok=True);m=json.loads((P.parent/'inputs.json').read_text());n=m['N'];d=m['D']
 x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,d))[:n];g=np.memmap(m['graph'],'u4',mode='r',shape=(n,64));e=Engine(x,g);ex=Exporter(x,g)
 qs=np.load(P.parent/'followup/queries.npy');gt=np.load(P.parent/'followup/gt.npz')['ids'];cal,test=qs[:4096],qs[4096:];rng=np.random.default_rng(20261206);chosen=rng.choice(4096,256,replace=False);np.save(out/'sample_qids.npy',chosen)
 rows=[];selection={};layouts={}
 for name in ['graph_bnp','train_paths']:
  z=np.load(P.parent/f'layout_{name}.npz');layouts[name]=(z['perm'],z['inv'],3);z['inv'].tofile(out/f'{name}.inv')
 for width in [4,16]:
  for mode,name,extra in [('A','graph_bnp',False),('B','graph_bnp',True),('C','train_paths',True)]:
   tag=f'{mode}_w{width}';layout=layouts[name];measurements={}
   def measure(L):
    f=out/f'cal_{tag}_L{L}.npz'
    if f.exists():z=np.load(f);a,s=z['answers'],z['stats'];elapsed=0
    else:
     a,s,_,elapsed=e.run(cal,layout,L=L,width=width,extra=extra,threads=4);np.savez(f,answers=a,stats=s)
    r=dict(mode=mode,width=width,L=L,**summary(a,s,gt[:4096],elapsed));measurements[L]=r;rows.append(r);print('CAL',tag,L,r['recall'],flush=True);return r['recall']
   lo=16;hi=256
   if measure(hi)<.955:hi=512;assert measure(hi)>=.955
   while hi-lo>1:
    mid=(lo+hi)//2
    if measure(mid)>=.955:hi=mid
    else:lo=mid
   if hi not in measurements:measure(hi)
   selection[tag]=dict(L=hi,width=width,mode=mode,layout=name,extra=extra,cal_recall=measurements[hi]['recall'])
 # No test execution has occurred before this selection file.
 (out/'selection.json').write_text(json.dumps(dict(target=.955,selected=selection,calibration=rows,latency_sample=256,latency_qid_seed=20261206),indent=2))
 results=[]
 for tag,spec in selection.items():
  layout=layouts[spec['layout']];L=spec['L'];width=spec['width'];extra=spec['extra']
  a,s,_,elapsed=e.run(test,layout,L=L,width=width,extra=extra,threads=4);np.savez(out/f'test_{tag}.npz',answers=a,stats=s)
  results.append(dict(tag=tag,**spec,**summary(a,s,gt[4096:],elapsed)))
  folder=out/tag;folder.mkdir(exist_ok=True)
  for j,qi in enumerate(chosen):
   path=folder/f'{j:04}.bin';aa,ss=ex.run(test[qi],layout,L,width,extra,path);t=read_trace(path)
   assert np.array_equal(aa,a[qi]) and np.array_equal(ss,s[qi])
   assert np.array_equal(t['answers'],aa) and np.array_equal(t['stats'],ss)
   if j%32==0:print('TRACE',tag,j,flush=True)
  (out/f'{tag}.list').write_text(''.join(str(folder/f'{j:04}.bin')+'\n' for j in range(len(chosen))))
  print('COMPLETE',tag,results[-1],flush=True)
 (out/'results.json').write_text(json.dumps(dict(selected_test=results,all_exported_outputs_identical=True,latency_sample_qids=chosen.tolist(),quality_test_queries=4096,trace_queries_per_variant=256),indent=2))
if __name__=='__main__':main()
