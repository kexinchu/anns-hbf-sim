"""SOURCE ONLY reusable Faiss1.15.0 single-query MIQ317 route adapter.
Preserves returned order; not the historical unsorted argpartition order.
No file/query reads, corpus access or search at import/construction.
"""
import hashlib
import numpy as np
import faiss

class FrozenMIQ317:
    """One retained MIQ owner and persistent input/output arrays; not thread-safe.

    route returns borrowed arrays valid until next route(). Consumers must copy
    when retaining provenance. Query conversion+search+cell conversion are online
    work. Construction is startup; cached output routes are not a serving path.
    """
    def __init__(self, centers, expected_content_sha256):
        assert faiss.__version__ == '1.15.0'
        centers = np.asarray(centers)
        assert centers.shape == (2, 1024, 64) and centers.dtype == np.float32
        assert np.isfinite(centers).all()
        self.centers = np.ascontiguousarray(centers).copy()
        actual = hashlib.sha256(self.centers.tobytes()).hexdigest()
        assert actual == expected_content_sha256
        self.centers_content_sha256 = actual
        faiss.omp_set_num_threads(1)
        self.miq = faiss.MultiIndexQuantizer(128, 2, 10)
        # Retained self.miq owns the pq/centroids SWIG view for its full lifetime.
        faiss.copy_array_to_vector(self.centers.ravel(), self.miq.pq.centroids)
        self.miq.is_trained = True
        self.miq.ntotal = 1 << 20
        self.query = np.empty((1, 128), dtype=np.float32)
        self.distances = np.empty((1, 317), dtype=np.float32)
        self.labels = np.empty((1, 317), dtype=np.int64)
        self.low = np.empty(317, dtype=np.int64)
        self.high = np.empty(317, dtype=np.int64)
        self.cells = np.empty(317, dtype=np.int32)
        self.qptr = faiss.swig_ptr(self.query)
        self.dptr = faiss.swig_ptr(self.distances)
        self.iptr = faiss.swig_ptr(self.labels)
        self.calls = 0

    def route(self, query_u8):
        query_u8 = np.asarray(query_u8)
        assert query_u8.shape == (128,) and query_u8.dtype == np.uint8
        # Include this conversion and both packed-ID operations in online timing.
        np.copyto(self.query[0], query_u8, casting='safe')
        self.miq.search_c(1, self.qptr, 317, self.dptr, self.iptr)
        labels = self.labels[0]
        np.bitwise_and(labels, 1023, out=self.low)
        np.left_shift(self.low, 10, out=self.low)
        np.right_shift(labels, 10, out=self.high)
        np.add(self.low, self.high, out=self.low)
        np.copyto(self.cells, self.low, casting='unsafe')
        self.calls += 1
        return self.cells, self.distances[0]

    def audit_current(self):
        """Correctness audit outside timed serving region, never a route repair."""
        assert self.calls > 0
        labels = self.labels[0]
        assert labels.shape == (317,) and np.all((labels >= 0) & (labels < 1 << 20))
        assert len(np.unique(self.cells)) == 317
        assert np.all((self.cells >= 0) & (self.cells < 1 << 20))
        assert np.isfinite(self.distances).all()
        assert np.all(self.distances[0, 1:] >= self.distances[0, :-1])
        expected = ((labels & 1023) << 10) + (labels >> 10)
        assert np.array_equal(self.cells.astype(np.int64), expected)
        return dict(cells=self.cells.copy(), distances=self.distances[0].copy(),
                    packed_labels=labels.copy(), calls=self.calls,
                    centers_content_sha256=self.centers_content_sha256,
                    policy='Faiss1.15.0 MIQ128_2x10 nprobe317 returned order; no resort')
