import os,time,json,ctypes as C,sys,gc,hashlib,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for k,s in [('CUPY_CACHE_DIR','cupy-cache'),('CUDA_CACHE_PATH','cuda-cache'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg-cache')]:
 os.environ[k]=str(ROOT/s);(ROOT/s).mkdir(exist_ok=True)
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import numpy as np,cupy as cp,faiss
sys.path.insert(0,'/home/kec23008/hbf-gpu-strong-kernels-2026-11-19')
sys.path.insert(0,str(ROOT.parent))
from blas import lib,handle,alpha,beta,set_stream
from grouped_blas import GroupedBlas, _library
from list_kernels import LIST_SRC
ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','tune','confirm','pipeline','profile'],required=True);ap.add_argument('--method',default='cut_sep');ap.add_argument('--batch',type=int,default=1024);ap.add_argument('--parts',type=int,default=1);ap.add_argument('--streams',type=int,default=1);ap.add_argument('--policy',choices=['query','list'],default='query');args=ap.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
cp.get_default_memory_pool().set_limit(size=30*1024**3)
lib.cublasSetMathMode.argtypes=[C.c_void_p,C.c_int];assert lib.cublasSetMathMode(handle,2)==0
lib.cublasSgemmBatched.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_int]
d=np.load('/home/kec23008/hbf-gpu-endtoend-2026-11-19/test2048.npz');q=d['queries'];gt=d['gt'];sizes=d['sizes'];offsets=d['offsets'];ids=d['ids']
validation=np.load('/home/kec23008/ivf-shared-layout-2026-11-18/refine_inputs/validation_queries.npz')['queries'];assert len(validation)>=1024
base=np.memmap('/home/kec23008/ANNS-Data/Text2Image10M/base.10M.fbin',dtype='<f4',mode='r',offset=8,shape=(10000000,200))
X=cp.empty((10000000+512,200),cp.float32)
for start in range(0,len(ids),100000):X[start:start+100000].set(np.ascontiguousarray(base[ids[start:start+100000]]))
X[len(ids):]=0;ID=cp.asarray(ids);S=cp.asarray(sizes);O=cp.asarray(offsets)
res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);res.setDefaultNullStreamAllDevices();cfg=faiss.GpuIndexFlatConfig();cfg.device=0;coarse=faiss.GpuIndexFlatIP(res,200,cfg);coarse.add(d['centroids'])
mod=cp.RawModule(code=(ROOT/'kernels.cu').read_text()+(ROOT/'extra.cu').read_text(),options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'));names=['group','classify','prepare','select_scores','merge','fused8','fused16','fused32','make_scan_tasks','scan128','pack_exact','select_exact','select_scores1024','select_exact1024'];func={n:mod.get_function(n) for n in names}
lmod=cp.RawModule(code=LIST_SRC,options=('--std=c++17','-I/usr/local/cuda/include','-DCCCL_DISABLE_NVFP8_SUPPORT','-DCCCL_DISABLE_NVFP6_SUPPORT','-DCCCL_DISABLE_NVFP4_SUPPORT'));scan1024=lmod.get_function('scan_tiles')
gblas=GroupedBlas(cp.cuda.Stream.null)
rt=C.CDLL(_library('libcudart.so.12','cuda_runtime'));record_external=rt.cudaEventRecordWithFlags;record_external.argtypes=[C.c_void_p,C.c_void_p,C.c_uint];record_external.restype=C.c_int
print('READY',gblas.info,flush=True)
