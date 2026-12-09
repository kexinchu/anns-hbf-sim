import pathlib,numpy as np,json,sys
p=pathlib.Path(sys.argv[1]);c=np.load(p/'codes.npy',mmap_mode='r');cent=np.load(p/'centroids.npy');r=np.memmap('/home/kec23008/quake/data/sift/sift_base.fvecs',dtype='int32',mode='r');x=r.reshape(-1,129)[:,1:].view('float32');ids=np.random.default_rng(785).choice(len(x),64,False);gap=0.
for i in ids:
 for m in range(16):
  d=np.sum((cent[m].astype('float64')-x[i,m*8:(m+1)*8])**2,axis=1)
  e=float(d[int(c[i,m])]-d.min());gap=max(gap,e);assert e<=1e-3
result={'sample_vectors':64,'subquantizer_assignments_checked':1024,'maximum_assignment_excess_distance':gap,'independent_float64_nearest_centroid_check':True};(p/'code-audit.json').write_text(json.dumps(result,indent=2));print(result)
