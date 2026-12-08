"""Reproducer for the observed installed cuVS/CuPy cuBLAS initialization issue.

Run in a fresh process with CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0.
No workload data or index is needed. This is a software failure diagnostic,
not an ANNS performance result. Observed on 2026-11-24: cuvs-first fails at
B128 SGEMM after the B8/BF calls; cupy-first succeeds before and after BF.
"""
import sys
import cupy as cp
mode=sys.argv[1]
if mode=='cuvs-first':
 from cuvs.neighbors import brute_force
 for b in [8,128]:
  x=cp.zeros((32768,512),cp.float32);q=cp.zeros((b,512),cp.float32)
  try:
   out=q@x.T;cp.cuda.runtime.deviceSynchronize();print('first',b,float(out[0,0]),flush=True)
  except Exception as ex:print('firstfail',b,repr(ex),flush=True)
  idx=brute_force.build(cp.zeros((4096,512),cp.float32));brute_force.search(idx,q,1280)
  try:
   out=q@x.T;cp.cuda.runtime.deviceSynchronize();print('postbf',b,float(out[0,0]),flush=True)
  except Exception as ex:print('postfail',b,repr(ex),flush=True)
elif mode=='cupy-first':
 x=cp.zeros((32768,512),cp.float32);q=cp.zeros((128,512),cp.float32)
 out=q@x.T;cp.cuda.runtime.deviceSynchronize();print('preload ok',flush=True)
 from cuvs.neighbors import brute_force
 idx=brute_force.build(cp.zeros((4096,512),cp.float32));brute_force.search(idx,q,1280)
 out=q@x.T;cp.cuda.runtime.deviceSynchronize();print('post BF ok',flush=True)
else:raise ValueError(mode)
