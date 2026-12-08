"""Serialize frozen training traces and Gorder layout for exact swap evaluation."""
import json
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
s=r.parent/'hnsw-layout-generalization'
traces=json.loads((s/'train4096_io_trace.json').read_text())
pages=np.load(s/'layouts/gorder.npy').astype(np.uint32)//8
with (r/'objective_input.bin').open('wb') as f:
 np.array([len(pages),len(traces)],dtype='<u4').tofile(f)
 pages.tofile(f)
 for query in traces:
  np.array([len(query)],dtype='<u4').tofile(f)
  for wave in query:
   np.array([len(wave)],dtype='<u4').tofile(f)
   np.array(wave,dtype='<u4').tofile(f)
