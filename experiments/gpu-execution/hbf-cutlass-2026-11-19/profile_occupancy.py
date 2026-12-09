from pathlib import Path
s=Path('bench_final.py').read_text().split('bestbn=json.load')[0];exec(s)
cl=C.CDLL('./libcutlass_occupancy.so');cl.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];cl.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];cl.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p]
cfg=json.load(open('occupancy_control.json'))['best']['true'];run_cut(cfg,True);run_cut(cfg,True);print('optimized fused profile complete',flush=True)
