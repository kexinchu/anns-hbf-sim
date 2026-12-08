from pathlib import Path
ROOT=Path('/home/kec23008/hbf-shape-topk-2026-11-20')
s=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20/profile_retrieval.py').read_text()
s=s.replace("OUT=Path('/home/kec23008/hbf-retrieval-profile-2026-11-20')", "OUT=Path('/home/kec23008/hbf-shape-topk-2026-11-20/profile')")
injection="""sel=C.CDLL('/home/kec23008/hbf-shape-topk-2026-11-20/libselection_scalar.so');sel.select_new.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p]
basecl=cl
class Proxy:
 launch=basecl.launch
 pack_launch=basecl.pack_launch
 @staticmethod
 def select_launch(bn,nt,a,stream):return sel.select_new(0,nt,a,stream)
cl=Proxy()
"""
s=s.replace("ref=np.load('final_answers_cut_exact.npy')",injection+"ref=np.load('final_answers_cut_exact.npy')")
exec(s)
