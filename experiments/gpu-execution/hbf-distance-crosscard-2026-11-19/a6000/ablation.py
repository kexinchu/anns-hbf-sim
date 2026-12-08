exec(open('benchmark.py').read().split('for name in arrays:\n    for _ in range(10):')[0])
lut_src=src[src.index('extern "C" __global__ void l2_fp8'):]
lut_src=lut_src.replace('l2_fp8(', 'l2_fp8_lut(').replace('const __nv_fp8_e4m3*','const unsigned char*')
lut_src=lut_src.replace('float* __restrict__ out, int K)', 'float* __restrict__ out, int K, const float* lut)')
lut_src=lut_src.replace('__shared__ float qs[96];','__shared__ float qs[96]; __shared__ float table[256]; table[threadIdx.x]=lut[threadIdx.x];')
lut_src=lut_src.replace('float(x[d])','table[x[d]]')
table_src=r'''
#include <cuda_fp8.h>
extern "C" __global__ void make_table(float* out){
  __nv_fp8_e4m3 f; f.__x=(unsigned char)threadIdx.x; out[threadIdx.x]=float(f);
}
'''
lut=cp.empty(256,dtype=cp.float32)
cp.RawKernel(table_src,'make_table')((1,),(256,),(lut,))
lut_kernel=cp.RawKernel(lut_src,'l2_fp8_lut')
out_lut=cp.empty_like(outs['fp8'])
def lut_launch(): lut_kernel(((K+255)//256,B),(256,),(xf,q,out_lut,K,lut))
launch('fp8');lut_launch();cp.cuda.runtime.deviceSynchronize()
assert bool(cp.all(out_lut==outs['fp8']).item()), 'Full output mismatch'
if os.getenv('PROFILE_LUT'): raise SystemExit(0)
rows=[]
for rnd in range(3):
    order=['fp8','lut'] if rnd%2==0 else ['lut','fp8']
    for n in order:
        fn=lut_launch if n=='lut' else lambda:launch('fp8')
        for _ in range(10):fn()
        a,b=cp.cuda.Event(),cp.cuda.Event();a.record()
        for _ in range(30):fn()
        b.record();b.synchronize()
        rows.append({'round':rnd,'name':n,'ms':cp.cuda.get_elapsed_time(a,b)/30})
pathlib.Path('ablation.json').write_text(json.dumps({'rows':rows,'full_1048576_output_exact_match':True},indent=2))
pathlib.Path('lut_kernel.cu').write_text(lut_src)
print(rows)
