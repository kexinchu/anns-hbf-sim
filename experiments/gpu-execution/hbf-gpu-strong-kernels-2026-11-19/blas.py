import ctypes as C
import cupy as cp
lib=C.CDLL('libcublas.so.12')
lib.cublasCreate_v2.argtypes=[C.POINTER(C.c_void_p)]
lib.cublasSetStream_v2.argtypes=[C.c_void_p,C.c_void_p]
lib.cublasSgemm_v2.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.POINTER(C.c_float),C.c_void_p,C.c_int]
handle=C.c_void_p();assert lib.cublasCreate_v2(C.byref(handle))==0
alpha=C.c_float(1.);beta=C.c_float(0.)
def set_stream():assert lib.cublasSetStream_v2(handle,C.c_void_p(cp.cuda.get_current_stream().ptr))==0
def gemm(a,v,s):
 # Row-major s=a@v.T; express the transpose as column-major v@a.T.
 status=lib.cublasSgemm_v2(handle,1,0,len(v),len(a),200,C.byref(alpha),C.c_void_p(v.data.ptr),200,C.c_void_p(a.data.ptr),200,C.byref(beta),C.c_void_p(s.data.ptr),len(v))
 if status:raise RuntimeError('cublasSgemm status '+str(status))
