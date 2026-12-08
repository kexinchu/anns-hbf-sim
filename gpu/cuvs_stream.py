"""Set/get a cuVS stream via the installed public C ABI.

Workaround for the local Python Resources(stream=ptr) path, which segfaulted
inside both build and from_graph. Verify the actual stored pointer explicitly.
"""
import ctypes,sys,pathlib
from cuvs.common import Resources
_lib=ctypes.CDLL(str(pathlib.Path(sys.prefix)/'lib/libcuvs_c.so'))
_lib.cuvsStreamSet.argtypes=[ctypes.c_size_t,ctypes.c_void_p];_lib.cuvsStreamSet.restype=ctypes.c_int
_lib.cuvsStreamGet.argtypes=[ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)];_lib.cuvsStreamGet.restype=ctypes.c_int
def resources_for(stream):
 r=Resources();h=r.get_c_obj();assert _lib.cuvsStreamSet(h,stream.ptr)==1
 actual=ctypes.c_void_p();assert _lib.cuvsStreamGet(h,ctypes.byref(actual))==1
 assert actual.value==stream.ptr
 return r
