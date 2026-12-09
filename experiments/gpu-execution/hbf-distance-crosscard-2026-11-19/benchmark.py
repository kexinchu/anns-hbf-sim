import cupy as cp
import numpy as np
import json, hashlib, pathlib, subprocess, os

B, K, D = 64, 16384, 96
cp.random.seed(20261119)
src = r'''
#include <cuda_bf16.h>
#include <cuda_fp8.h>
extern "C" __global__ void encode(const float* x, __nv_bfloat16* b, __nv_fp8_e4m3* f, int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){ b[i]=__float2bfloat16(x[i]); f[i]=__nv_fp8_e4m3(x[i]); }
}
'''
for name, typ, load in [('fp32','float','x[d]'),('bf16','__nv_bfloat16','__bfloat162float(x[d])'),('fp8','__nv_fp8_e4m3','float(x[d])')]:
    src += f'''
extern "C" __global__ void l2_{name}(const {typ}* __restrict__ X, const float* __restrict__ q,
                                    float* __restrict__ out, int K) {{
  __shared__ float qs[96];
  if(threadIdx.x<96) qs[threadIdx.x]=q[blockIdx.y*96+threadIdx.x];
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=K) return;
  const {typ}* x=X+((size_t)blockIdx.y*K+i)*96;
  float s=0.f;
  #pragma unroll
  for(int d=0;d<96;++d){{float diff={load}-qs[d];s=fmaf(diff,diff,s);}}
  out[(size_t)blockIdx.y*K+i]=s;
}}
'''
mod=cp.RawModule(code=src,options=('--std=c++17',))
rng=np.random.RandomState(20261119)
X=cp.asarray(rng.random_sample((B,K,D)).astype(np.float32))
q=cp.asarray(rng.random_sample((B,D)).astype(np.float32))
xb=cp.empty(X.shape,dtype=cp.uint16); xf=cp.empty(X.shape,dtype=cp.uint8)
mod.get_function('encode')(((X.size+255)//256,),(256,),(X,xb,xf,X.size))
arrays={'fp32':X,'bf16':xb,'fp8':xf}
outs={name:cp.empty((B,K),dtype=cp.float32) for name in arrays}
kernels={name:mod.get_function('l2_'+name) for name in arrays}
def launch(name): kernels[name](((K+255)//256,B),(256,),(arrays[name],q,outs[name],K))
for name in arrays:
    for _ in range(10): launch(name)
cp.cuda.runtime.deviceSynchronize()
pathlib.Path('kernel.cu').write_text(src)
if os.getenv('PROFILE_ONLY'):
    for name in arrays: launch(name)
    cp.cuda.runtime.deviceSynchronize()
    raise SystemExit(0)
rows=[]
for round_id in range(3):
    names=list(arrays); names=names[round_id:]+names[:round_id]
    for name in names:
        start,end=cp.cuda.Event(),cp.cuda.Event()
        start.record()
        for _ in range(30): launch(name)
        end.record();end.synchronize()
        ms=cp.cuda.get_elapsed_time(start,end)/30
        rows.append(dict(round=round_id,format=name,mean_ms=ms,
                         effective_candidate_GBs=X.size*arrays[name].dtype.itemsize/(ms*1e6),
                         screenshot_convention_TFLOPs=B*K*D*2/(ms*1e9)))
ref=cp.asnumpy(outs['fp32'][0,:1024]); quality={}
for name in arrays:
    a=cp.asnumpy(outs[name][0,:1024])
    quality[name]={'median_relative_error':float(np.median(np.abs(a-ref)/np.maximum(np.abs(ref),1e-20))),
                   'top32_overlap':len(set(np.argsort(a)[:32])&set(np.argsort(ref)[:32]))}
result={'device':cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        'B':B,'K':K,'D':D,'seed':20261119,'warmup':10,'repeats':30,'rounds':3,
        'cupy':cp.__version__,'cuda_runtime':cp.cuda.runtime.runtimeGetVersion(),
        'source_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        'kernel_sha256':hashlib.sha256(src.encode()).hexdigest(),
        'input_sha256':{n:hashlib.sha256(cp.asnumpy(a).tobytes()).hexdigest() for n,a in dict(arrays,q=q).items()},
        'compute_capability':cp.cuda.Device().compute_capability,
        'rows':rows,'quality_first_query_first1024':quality,
        'notes':['Reconstructed low-precision variants of recovered original FP32 kernel.',
                 'FP32 query and arithmetic; storage conversion excluded; no Tensor Cores.',
                 'TFLOP/s follows screenshot 2D convention; subtraction makes full operation count 3D.',
                 'Candidate bytes/time is effective bandwidth, not measured DRAM traffic.'],
        'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True)}
pathlib.Path('result.json').write_text(json.dumps(result,indent=2))
pathlib.Path('kernel.cu').write_text(src)
print(json.dumps(result,indent=2))
