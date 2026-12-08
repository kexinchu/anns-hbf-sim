"""External timestamp nodes for a CUDA Graph, using CUDA runtime's public ABI.

cuda_runtime_api.h specifies cudaEventRecordWithFlags(..., cudaEventRecordExternal)
for an explicit event node during capture; driver_types.h defines this flag as 1.
CuPy's installed Event.record interface does not expose that flag.
"""
import ctypes, pathlib, sys
_candidates=[]
if pathlib.Path('/proc/self/maps').exists():
 _candidates=[line.split()[-1] for line in pathlib.Path('/proc/self/maps').read_text().splitlines() if '/libcudart.so' in line]
_candidates += [str(pathlib.Path(sys.prefix)/'lib/libcudart.so')]
_runtime=ctypes.CDLL(next(p for p in _candidates if pathlib.Path(p).is_file()))
_record=_runtime.cudaEventRecordWithFlags
_record.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint];_record.restype=ctypes.c_int
def record_external(event,stream):
 rc=_record(event.ptr,stream.ptr,1)
 if rc:raise RuntimeError(f'cudaEventRecordWithFlags failed: {rc}')
