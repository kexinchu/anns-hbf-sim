import ast,socket
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent;D=P.parent/'hbf-outofcore-2026-11-20'
def kernel(path,name):
 for node in ast.parse(path.read_text()).body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value.args[0])
 raise RuntimeError(name)
b=kernel(D/'producer/adaptive_native_producer.py','BUILD').replace('__shared__ int a[512]','int qi=blockIdx.y; cells+=qi*317; m+=qi*317*4; ends+=qi*317; prefix+=qi*317; __shared__ int a[512]').replace('int*prefix){','int*prefix,int tile){').replace('(n+255)/256','(n+tile-1)/tile')
l=kernel(D/'producer/adaptive_native_producer.py','LUT').replace('int ks){int i=','int ks){int qi=blockIdx.y;cells+=qi*317;q+=qi*128;table+=(long long)qi*317*8*ks;int i=')
s=kernel(D/'producer_strong.py','shared_scan')
(P/'compiled_core.cu').write_text('#include <cuda_runtime.h>\n'+b+'\n'+l+'\n'+s+'\n'+(P/'compiled_tail.cu').read_text())
