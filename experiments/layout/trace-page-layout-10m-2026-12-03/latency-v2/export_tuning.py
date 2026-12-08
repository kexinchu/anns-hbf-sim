"""Freeze calibration query IDs before timing; reuse quality splits and fixed layouts."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
from trace_io import P,Exporter,read_trace
V1=Path(os.environ.get('V1_PATH',str(P.parent/'latency-v1')));ROOT=V1.parent;sys.path.insert(0,str(ROOT));from runner import Engine,summary

def main():
 assert json.loads((P/'events_small/validation.json').read_text())['pass_'];gate=json.loads((P/'gpu/control_pipeline.json').read_text());assert gate['control_gate']['accepted'] and gate['pipeline_gate']['accepted']
 out=P/'data';out.mkdir(exist_ok=True);m=json.loads((ROOT/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:m['N']];g=np.memmap(m['graph'],'u4',mode='r',shape=(m['N'],64));e=Engine(x,g);ex=Exporter(x,g);qs=np.load(ROOT/'followup/queries.npy');gt=np.load(ROOT/'followup/gt.npz')['ids'];calids=np.random.default_rng(2026120401).choice(4096,8,False);testids=np.load(V1/'data/sample_qids.npy')[:8];sel=json.loads((V1/'data/selection.json').read_text())['selected'];(out/'frozen.json').write_text(json.dumps(dict(calibration_qids=calids.tolist(),test_qids=testids.tolist(),widths=[4,16],tiles=[8,32],frames=32,concurrency=8,quality_target=.955,selection='calibration mean response; shared best accepted per-shape GPU dispatcher; no test latency selection'),indent=2))
 np.save(out/'gt_cal8.npy',gt[calids,:10]);np.save(out/'gt_test8.npy',gt[4096+testids,:10])
 layouts={}
 for name in ['graph_bnp','train_paths']:
  z=np.load(ROOT/f'layout_{name}.npz');layouts[name]=(z['perm'],z['inv'],3);z['inv'].tofile(out/f'{name}.inv')
 quality=[];checks=[]
 for width in [4,16]:
  for mode,base_mode,flag in [('A','A',0),('Ac','A',2),('B','B',1),('C','C',1)]:
   s=sel[f'{base_mode}_w{width}'];layout=layouts[s['layout']]
   for split,qindex,levels in [('cal',calids,[('',1)]),('test',testids,[('_lo',.875),('',1),('_hi',1.125)])]:
    for suffix,ratio in levels:
     L=round(s['L']*ratio);tag=f'{mode}_w{width}{suffix}';oldtag=f'{base_mode}_w{width}{suffix}';folder=out/split/tag;folder.mkdir(parents=True,exist_ok=True);queries=qs[:4096] if split=='cal' else qs[4096:];paths=[]
     if split=='test':
      oldfile=V1/'data'/f'test_{oldtag}.npz';local=out/f'quality_{oldtag}.npz'
      if oldfile.exists():z=np.load(oldfile);ans,stats=z['answers'],z['stats'];elapsed=0
      elif local.exists():z=np.load(local);ans,stats=z['answers'],z['stats'];elapsed=0
      else:ans,stats,_,elapsed=e.run(queries,layout,L=L,width=width,extra=flag==1,threads=2);np.savez(local,answers=ans,stats=stats)
      quality.append(dict(tag=tag,mode=mode,width=width,L=L,layout=s['layout'],**summary(ans,stats,gt[4096:],elapsed)))
     else:ans,stats,_,_=e.run(queries[qindex],layout,L=L,width=width,extra=flag==1,threads=2)
     for j,qi in enumerate(qindex):
      path=folder/f'{j:04}.bin';a,st=ex.run(queries[qi],layout,L,width,flag,path);t=read_trace(path);idx=int(qi) if split=='test' else j;assert np.array_equal(a,ans[idx]);assert np.array_equal(st[[0,1,4,5]],stats[idx,[0,1,4,5]])
      if mode=='Ac':
       a_trace=read_trace(out/split/f'A_w{width}{suffix}'/f'{j:04}.bin');assert len(a_trace['waves'])==len(t['waves'])
       for wa,wc in zip(a_trace['waves'],t['waves']):
        for key in ['parents','required','fresh','nav']:assert np.array_equal(wa[key],wc[key])
       assert np.array_equal(a_trace['answers'],t['answers'])
      else:assert st[2]==stats[idx,2]
      computed=set();discovered=set();loaded=set()
      for w in t['waves']:
       assert set(map(int,w['parents']))<=discovered
       for page in w['fresh']:assert int(page) not in loaded;loaded.add(int(page))
       for v in w['ids']:assert int(v) not in computed and int(layout[1][v])//3 in loaded;computed.add(int(v))
       assert set(map(int,w['nav']))<=computed and not(set(map(int,w['nav']))&discovered);discovered.update(map(int,w['nav']))
      assert len(computed)==st[2];paths.append(str(path));checks.append(dict(split=split,tag=tag,query=int(qi),pages=int(st[0]),computed=int(st[2])))
     (out/split/f'{tag}.list').write_text('\n'.join(paths)+'\n');print('EXPORTED',split,tag,L,flush=True)
 for row in quality:
  if row['mode']=='Ac':row['scored']=None;row['page_mate_scored']=None;row['scoring_note']='Quality/navigation counters reuse A; full4096 Ac physical score counts not measured.'
 (out/'quality.json').write_text(json.dumps(quality,indent=2));(out/'validation.json').write_text(json.dumps(dict(pass_=True,traces=len(checks),checks=checks),indent=2))
if __name__=='__main__':main()
