import h5py,numpy as np,json
from pathlib import Path
r=Path('/data/gpu-rabitq-feedback-highdim')
with h5py.File(r/'gist.hdf5','r') as f:
 print({k:(v.shape,str(v.dtype)) for k,v in f.items()},flush=True)
 assert f['train'].shape==(1000000,960)
 with open(r/'base.f32','wb') as out:
  for start in range(0,1000000,25000):np.asarray(f['train'][start:start+25000],dtype=np.float32).tofile(out)
 np.asarray(f['test'][:512],dtype=np.float32).tofile(r/'queries.f32')
 np.asarray(f['neighbors'][:512,:10],dtype=np.uint32).tofile(r/'truth.u32')
 (r/'data_manifest.json').write_text(json.dumps({'source':'https://ann-benchmarks.com/gist-960-euclidean.hdf5','shapes':{k:list(v.shape) for k,v in f.items()},'queries':'0:64 calibration;64:512 evaluation','truth':'provided exact neighbors first 10','native_dim':960,'padded_dim':1024},indent=2))
print('PREPARED',flush=True)
