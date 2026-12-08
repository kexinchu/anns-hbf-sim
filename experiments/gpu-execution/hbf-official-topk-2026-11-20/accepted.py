"""Strong measured baseline: unchanged GEMM + cuVS distributed whole-list top10."""
import sys
sys.path.insert(0,'/home/kec23008/hbf-official-topk-2026-11-20')
from bench_direct import *
def retrieve():return run_cut(1,False,direct_mode=3,chunk=0)
if __name__=='__main__':
 ans,r=retrieve();r.update(quality(ans,ref));print(json.dumps(r,indent=2))
