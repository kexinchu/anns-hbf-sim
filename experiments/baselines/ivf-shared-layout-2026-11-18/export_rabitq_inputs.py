"""Export the frozen shared DEEP clusters and validation inputs on a remote host."""
import socket
assert socket.gethostname().startswith(('cloudsys', 'kexin-server'))
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
source = root / 'data'
out = root / 'rabitq_inputs'
out.mkdir(exist_ok=True)
centers = np.load(source / 'centroids.npy').astype('<f4')
with (out / 'centroids.fvecs').open('wb') as stream:
    for row in centers:
        np.asarray([len(row)], dtype='<i4').tofile(stream)
        row.tofile(stream)
labels = np.load(source / 'base_labels.npy')
with (out / 'labels.ivecs').open('wb') as stream:
    for begin in range(0, len(labels), 100000):
        block = labels[begin:begin+100000]
        records = np.ones((len(block), 2), dtype='<i4')
        records[:, 1] = block
        records.tofile(stream)
queries = np.load(source / 'validation_queries.npz')['queries']
with (out / 'validation.fbin').open('wb') as stream:
    np.asarray(queries.shape, dtype='<i4').tofile(stream)
    queries.astype('<f4').tofile(stream)
gt = np.load(source / 'validation_gt.npz')
with (out / 'validation.gt').open('wb') as stream:
    np.asarray(gt['ids'].shape, dtype='<i4').tofile(stream)
    gt['ids'].astype('<u4').tofile(stream)
    gt['distances'].astype('<f4').tofile(stream)
print(out, len(labels), queries.shape)
