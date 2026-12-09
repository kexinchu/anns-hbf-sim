import cupy as cp,numpy as np
from pathlib import Path
from kernels import module
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');P=Path('/home/kec23008/hbf-real-rerank-2026-11-19')
dx=cp.asarray(np.load(P/'bf16.npy',mmap_mode='r')[:128]);dq=cp.asarray(np.load(R/'refine_inputs/test_queries.npz')['queries'][:128]);ds=cp.empty((128,1024),cp.float32);out=cp.empty((128,10),cp.int32);mod=module()
for rep in range(2):
 mod.get_function('scalar_bf16_aos')((4,128),(256,),(dx,dq,ds))
 mod.get_function('warp_bf16')((128,128),(256,),(dx,dq,ds))
 mod.get_function('fused_bf16')((128,),(256,),(dx,dq,out))
 cp.cuda.runtime.deviceSynchronize()
