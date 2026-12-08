"""Paid features reusing the ordinary router's legal per-half coarse scores.
No new distance computation is hidden in the timed endpoint. Routing itself is
outside the common producer boundary for all policies, as in the fixed baseline.
"""
import numpy as np
from strong_policy_features import compile_full8,runtime_features,assemble_features

def geometry_features(q,cells,half_scores):
    assert q.shape==(128,) and q.dtype==np.float32
    assert half_scores.shape==(2,1024) and half_scores.dtype==np.float32
    # Router scores are ||c||^2 -2<c,q>; query norm is needed only for ratios.
    norm=np.sum(q*q,dtype='f4')
    ordered=np.sort(half_scores[0,cells//1024]+half_scores[1,cells%1024]+norm)[:101]
    assert np.isfinite(ordered).all() and ordered[0]>=0
    return np.asarray([float(ordered[0])]+[
        float(ordered[i-1]/max(float(ordered[0]),1e-12))
        for i in range(10,101,10)],dtype='f8')
