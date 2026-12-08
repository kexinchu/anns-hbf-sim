"""Remote-only B2048 retrieval: original packed index + new exact top-k + GEMM carveout50."""
import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
# Explicitly execute prior accepted module to avoid same-name import recursion.
from pathlib import Path
exec(Path('/home/kec23008/hbf-shape-topk-2026-11-20/accepted.py').read_text().split("if __name__=='__main__':")[0])
cl=bind('/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so');cl.set_carveout.argtypes=[C.c_int];cl.set_carveout(50)
def retrieve():return run_cut(1,False,selector=0)
if __name__=='__main__':
 ans,r=retrieve();r.update(quality(ans,ref));print(json.dumps(r,indent=2))
