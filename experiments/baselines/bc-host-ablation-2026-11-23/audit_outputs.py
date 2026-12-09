#!/usr/bin/env python3
"""Recompute native answers using original FP32 vectors in FP64 arithmetic."""
import argparse,json,hashlib,struct,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert not a.out.exists()
def mat(path,dtype):
 with path.open('rb') as f:n,d=struct.unpack('<II',f.read(8))
 return np.memmap(path,dtype=dtype,mode='r',offset=8,shape=(n,d))
base=mat(a.data/'base.fbin','<f4');report=[]
configs=list(a.cases.rglob('configuration.json'))+list(a.cases.rglob('case.json'))+list(a.cases.rglob('config.json'))
for cfgpath in sorted(configs):
 d=cfgpath.parent
 if not (d/'summary.json').exists():continue
 cfg=json.loads(cfgpath.read_text());cfg=cfg.get('args',cfg);s=json.loads((d/'summary.json').read_text());split=cfg['split'];L=cfg['L']
 q=mat(a.data/(split+'.fbin'),'<f4');gt=mat(a.data/(split+'.truth'),'<u4')
 if (d/f'native.L{L}.jsonl').exists():
  rows=[json.loads(l) for l in (d/f'native.L{L}.jsonl').read_text().splitlines()]
  ids=np.asarray([x['ids'] for x in rows]);dist=np.asarray([x['distances'] for x in rows]);source=d/f'native.L{L}.jsonl'
 else:
  prefix='native' if (d/f'native_{L}_idx_uint32.bin').exists() else 'results'
  ids=mat(d/f'{prefix}_{L}_idx_uint32.bin','<u4');dist=mat(d/f'{prefix}_{L}_dists_float.bin','<f4');source=d/f'{prefix}_{L}_dists_float.bin'
 assert len(ids)==len(q) and ids.shape[1]==10
 maxerr=0;recall=[]
 for i,ii in enumerate(ids):
  assert len(set(map(int,ii)))==10 and np.all((ii>=0)&(ii<len(base)))
  exact=np.square(base[ii].astype('f8')-q[i].astype('f8')).sum(axis=1)
  err=float(np.abs(exact-dist[i]).max());maxerr=max(maxerr,err)
  assert np.array_equal(exact,dist[i]),(d,i,err)
  assert np.all(dist[i][1:]>=dist[i][:-1])
  recall.append(len(set(map(int,ii))&set(map(int,gt[i,:10])))/10)
 rr=float(np.mean(recall));assert abs(rr-s['recall_at_10'])<1e-12
 report.append(dict(case=str(d.relative_to(a.cases)),queries=len(ids),distances=int(ids.size),maxerr=maxerr,recall=rr,output_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
a.out.write_text(json.dumps(dict(complete=True,cases=report,total_distances=sum(r['distances'] for r in report),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
print(len(report),'cases',sum(r['distances'] for r in report),'distances passed')
