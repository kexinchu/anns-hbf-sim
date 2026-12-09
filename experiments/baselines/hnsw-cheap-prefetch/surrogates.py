"""Reference scoring; timing claims must use the separately measured native path."""
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
class Surrogate:
    def __init__(self,name):
        self.name=name;self.corrected=name.startswith('pq') and name.endswith(('c','t'));self.trained=name.endswith('t');self.code_name=name[:-1] if self.corrected else name
        self.codes=np.load(R/f'codes_{self.code_name}.npy',mmap_mode='r')
        self.d=self.codes.shape[1]
        if name.startswith('pq'):
            self.centroids=np.load(R/f'centroids_{self.code_name}.npy')
            self.residual=np.load(R/f'residual_energy_{self.code_name}.npy') if self.corrected else None
            self.affine=np.load(R/f'query_calibration_{self.code_name}.npy') if self.trained else None
        else:
            self.basis=np.load(R/f'basis_{name}.npy');self.scales=np.load(R/f'scales_{name}.npy');self.mean=np.load(R/'mean_pca.npy')
    def prepare(self,q):
        if self.name.startswith('pq'):
            delta=self.centroids-np.asarray(q,np.float32).reshape(self.d,1,-1)
            lut=np.einsum('mkd,mkd->mk',delta,delta)
            if self.trained:
                a,b,c=self.affine;return a*lut+b*self.residual+c/self.d
            return lut+self.residual if self.corrected else lut
        return self.basis@(np.asarray(q,np.float32)-self.mean)
    def score(self,prepared,ids):
        ids=np.asarray(ids,dtype=np.int64)
        if not len(ids):return np.empty(0,np.float32)
        codes=self.codes[ids]
        if self.name.startswith('pq'):
            return prepared[np.arange(self.d)[None,:],codes].sum(axis=1,dtype=np.float32)
        delta=codes.astype(np.float32)*self.scales-prepared
        return np.einsum('nd,nd->n',delta,delta)
    def query_scores(self,query,vector):
        prepared=self.prepare(vector)
        return {'queue_scores':query['queue_scores'] if self.corrected else [self.score(prepared,ids).tolist() for ids in query['queue']],
                'frontier_scores':[self.score(prepared,ids).tolist() for ids in query['frontier_nodes']]}
