"""Accepted resident B2048 path: unchanged cfg1 GEMM + scalar cached exact top10.

Run from /home/kec23008/hbf-cutlass-2026-11-19 on the remote A6000.
Initialization loads the same index/test data; retrieve() measures CPU query to CPU IDs.
"""
import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
sel=C.CDLL(str(ROOT/'libselection_scalar.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
exec(s)
cl=libs['baseline']
def retrieve():
 return run_cut(1,False,selector=0)
if __name__=='__main__':
 ans,metrics=retrieve();metrics.update(quality(ans,ref));print(json.dumps(metrics,indent=2))
