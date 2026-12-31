from pathlib import Path

import cupy as cp
from cuvs.neighbors import vamana
import numpy as np

out = Path("build/tier-frontier/graph")
base = np.load("build/laion-ivf/data/base.npy", mmap_mode="r")
data = cp.asarray(base)
params = vamana.IndexParams(graph_degree=64, visited_size=128, queue_size=255, alpha=1.2,
                           vamana_iters=2, max_fraction=.005, reverse_batchsize=100000)
print("Vamana build", data.shape, flush=True)
index = vamana.build(params, data)
vamana.save(str(out / "vamana.bin"), index, include_dataset=False)
del index, params
print("serialized", flush=True)
