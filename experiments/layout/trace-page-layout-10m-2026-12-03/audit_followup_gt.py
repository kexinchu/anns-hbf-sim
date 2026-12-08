import json,time
import numpy as np
from runner import P
F=P/'followup';m=json.loads((P/'inputs.json').read_text());x=np.memmap(m['base'],'f4',mode='r',shape=(25000000,m['D']))[:m['N']]
chosen=[0,4095,4096,8191];q=np.load(F/'queries.npy')[chosen].astype('f8');bestd=np.full((4,10),-np.inf);besti=np.full((4,10),-1,'i8');t=time.monotonic()
for lo in range(0,len(x),100000):
 scores=q@np.asarray(x[lo:lo+100000]).astype('f8').T;pick=np.argpartition(-scores,9,axis=1)[:,:10];ds=np.concatenate([bestd,np.take_along_axis(scores,pick,1)],1);ids=np.concatenate([besti,pick+lo],1);order=np.argsort(-ds,axis=1,kind='stable')[:,:10];bestd=np.take_along_axis(ds,order,1);besti=np.take_along_axis(ids,order,1)
gt=np.load(F/'gt.npz')['ids'][chosen];overlap=[len(set(a)&set(b)) for a,b in zip(besti,gt)];out=dict(queries=chosen,top10_overlap=overlap,pass_=all(v==10 for v in overlap),seconds=time.monotonic()-t,method='independent numpy FP64 exhaustive IP')
(F/'independent_gt.json').write_text(json.dumps(out,indent=2));assert out['pass_'];print(json.dumps(out))
