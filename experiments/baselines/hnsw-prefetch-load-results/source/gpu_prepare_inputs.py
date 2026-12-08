from native_benchmark import Inputs,R,D
import numpy as np,json
G=R/'gpu_inputs';G.mkdir(exist_ok=True);x=Inputs('validation')
ids=np.full((x.nw,40),-1,np.int32);known=np.zeros((x.nw,40),np.float32);counts=np.zeros(x.nw,np.int32);qn=np.zeros(x.nw,np.int32)
for w in range(x.nw):
 k=x.kids[x.koff[w]:x.koff[w+1]];f=x.fids[x.foff[w]:x.foff[w+1]];a=np.r_[k,f];ids[w,:len(a)]=a;counts[w]=len(a);qn[w]=len(k);known[w,:len(k)]=x.kscores[x.koff[w]:x.koff[w+1]]
raw_ids=np.unique(x.fids);base=np.load(D/'base.npy',mmap_mode='r');raw=np.asarray(base[raw_ids],np.float32)
np.array([x.nq,x.nw,len(raw_ids)],np.int32).tofile(G/'header.bin')
for name,a in [('queries',x.q),('qoff',x.qoff.astype(np.int32)),('ids',ids),('known',known),('counts',counts),('qn',qn),('raw_ids',raw_ids),('raw',raw)]:a.tofile(G/f'{name}.bin')
for model in ['pq4','pq8','pq16','pca4','pca8','pca16']:
 for prefix in (['codes','centroids','residual_energy','query_calibration'] if model.startswith('pq') else ['codes','basis','scales']):np.load(R/f'{prefix}_{model}.npy').tofile(G/f'{prefix}_{model}.bin')
np.load(R/'mean_pca.npy').tofile(G/'mean_pca.bin')
(G/'manifest.json').write_text(json.dumps({'queries':x.nq,'waves':x.nw,'unique_frontier_vectors':len(raw_ids),'full_codes_n':1_000_000,'base_gpu_allocation_bytes':512_000_000,'sparse_raw_input_bytes':raw.nbytes,'scope':'validation only; every frontier uses its actual IDs; raw kernel calibration inputs not runtime legal access permission'},indent=2))
print((G/'manifest.json').read_text())
