from pathlib import Path
s=Path('/home/kec23008/hbf-shape-topk-2026-11-20/profile_winner.py').read_text()
s=s.replace('/home/kec23008/hbf-shape-topk-2026-11-20/profile','/home/kec23008/hbf-gemm-issue-2026-11-20/profile')
s=s.replace('basecl=cl',"basecl=C.CDLL('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');basecl.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];basecl.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];basecl.set_carveout.argtypes=[C.c_int];basecl.set_carveout(50)")
exec(s)
