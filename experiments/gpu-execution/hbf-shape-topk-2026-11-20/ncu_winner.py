import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from experiment import *
sel=C.CDLL(str(ROOT/'libselection_scalar.so'));sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
exec(s);cl=libs['baseline']
for i in range(2):ans,r=run_cut(1,False,selector=0);quality(ans,ref)
print('COMPLETE',flush=True)
