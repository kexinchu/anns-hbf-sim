from pathlib import Path
from collections import Counter
import numpy as np,csv,sys,json
sys.path.insert(0,str(Path.home()/'hbf-anns-gate1-20261112'))
from gpu_gate import matrix,D
x=matrix(D/'train.fbin');q=matrix(D/'test.fbin')[:128]
books=np.fromfile('books','f').reshape(2,128,16,4).astype('d')
unpack=lambda v:np.stack((v&15,v>>4),axis=-1).reshape(-1)
with open('page-labels.csv','w') as out,open('suffix.pages','rb') as f:
 wr=csv.writer(out);wr.writerow(('width','query','rank','raw_page','suffix_page','safe_to_skip','exact_top10','lb','tau'))
 for w in (16,32):
  ids=np.fromfile(f'test{w}.ids','i').reshape(128,w)
  hi=np.fromfile(f'test{w}.hi','B').reshape(128,w,64);truth=np.load(f'test{w}.truth.npy')
  for i,row in enumerate(ids):
   dist=np.square(x[row].astype('d')-q[i]).sum(1);tau=dist[:10].max();live=set(row[:10]//2);tmp=[]
   for j in range(10,w):
    v=row[j];f.seek(int(v//60)*4096+int(v%60)*68);lo=unpack(np.frombuffer(f.read(64),'B'));rad=np.frombuffer(f.read(4),'f')[0]
    dec=books[0,np.arange(128),unpack(hi[i,j])]+books[1,np.arange(128),lo];lb=max(0.,np.linalg.norm(q[i]-dec.ravel())-rad-1e-10)**2
    assert lb<=dist[j]+1e-10
    if lb<=tau+1e-10:live.add(v//2)
    tmp.append((j,v,lb))
   for j,v,lb in tmp:wr.writerow((w,i,j+1,v//2,v//60,int(v//2 not in live),int(v in truth[i]),lb,tau))
