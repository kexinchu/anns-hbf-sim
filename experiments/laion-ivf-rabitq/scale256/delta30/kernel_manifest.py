"""Archive the binaries used for this comparison by content hash, once."""
import hashlib
import json
from pathlib import Path
from kernel_build import OUT,ORIG,SRC

def sha(data): return hashlib.sha256(data).hexdigest()
def freeze(name, data):
    h=sha(data)
    dst=OUT/'frozen'/f'{name}_{h[:16]}.cubin'
    if not dst.exists():dst.write_bytes(data)
    assert sha(dst.read_bytes())==h
    return dict(file=str(dst.relative_to(Path.cwd())),sha256=h)
def nvrtc(key):
    raw=(Path.home()/'.cupy/kernel_cache'/f'{key}.cubin').read_bytes()
    assert hashlib.sha1(raw[40:]).hexdigest().encode()==raw[:40] and raw[40:44]==b'\x7fELF'
    return raw[40:]
def nvcc(name, audit):
    unit=OUT/f'short_{name}.cu'
    opts=('-DDELTA_AUDIT','-DFAST_RESET') if audit else ('-DFAST_RESET',)
    assert hashlib.sha256(unit.read_bytes()+str(opts).encode()).hexdigest()[:16]==name
    return unit.with_suffix('.cubin').read_bytes()

if __name__=='__main__':
    (OUT/'frozen').mkdir(exist_ok=True)
    data={
      'workload':{'corpus':'30M LAION, 512D','vram_gib':7,'microbatch':4,'probes':480,
                  'short_k':512,'long_k':256,'exact_k':10,'hot_long_ids':[0,6500000],
                  'page_address':'7500000 + floor(pid/8)','max_tickets_per_query':512,
                  'cold_hints_deduplicated_per':'physical page per microbatch',
                  'hbf':{'channels':16,'units_per_channel':1250,'sense_us':20,'global_qd':20000}},
      'source_pinned_object_sha256':sha((ORIG/'query_256.o').read_bytes()),
      'native_source_sha256':sha((ORIG/'query_256.cu').read_bytes()),
      'production_gate':json.loads((OUT/'calibration.json').read_text()),
      'initial_cpu_gate':json.loads((OUT/'calibration_cpu.json').read_text()),
      'calibration_note':'CPU reconstruction 0.4062444418668747 preceded native calibration 0.40624459087848663; startup uses native when available; both are cast to float32.',
      'inline':dict(config={'batch':4,'nvcc':False,'epilogue':False,'fast_reset':False,'audit':False},
          normal=freeze('inline',nvrtc('3cb8685a7354d92533b5a5d8ecfab65b6d7bf076')),
          audit=freeze('inline_audit',nvrtc('18ef70daa989c4eb41c31c10e7d7bd07c1cdd246')),
          host_library='build/delta30/kernel/serve_delta.so',host_sha256=sha((OUT/'serve_delta.so').read_bytes()),
          compiler='CuPy 13.6.0 RawModule + cuda_nvrtc_cu12 12.9.86, --std=c++17; CuPy passes -ftz=true'),
      'epilogue':dict(config={'batch':4,'nvcc':True,'epilogue':True,'fast_reset':True,'cta_commit':False,'audit':False},
          normal=freeze('epilogue',nvcc('2dda02d310754784',False)),audit=freeze('epilogue_audit',nvcc('e826dbec035698c2',True)),
          host_library='build/delta30/kernel/serve_delta_fast.so',host_sha256=sha((OUT/'serve_delta_fast.so').read_bytes()),
          compiler='NVIDIA NVCC V12.9.86, build cuda_12.9.r12.9/compiler.36037853_0; -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr --extended-lambda --cubin -DFAST_RESET',
          nvcc_url='https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz',
          nvcc_archive_sha256='7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35'),
      'commands_from_repo_root':[
        'source experiments/laion-ivf-rabitq/scale256/strongdram/env.sh',
        '.venv/bin/python experiments/laion-ivf-rabitq/scale256/delta30/kernel_build.py',
        'flock build/laion-ivf/scale/data/30m.gpu.lock .venv/bin/python experiments/laion-ivf-rabitq/scale256/delta30/kernel_calibrate.py',
        'bash experiments/laion-ivf-rabitq/scale256/delta30/online.sh --out build/delta30/reproduce_inline --audit-unforced --rates 650 675 700 725 750 775',
        'bash experiments/laion-ivf-rabitq/scale256/delta30/online.sh --out build/delta30/reproduce_epilogue --audit-unforced --kernel-options \'{"nvcc":true,"fast_reset":true,"epilogue":true}\' --rates 700 725 750 775',
        'flock build/laion-ivf/scale/data/30m.gpu.lock taskset -c 4-7 .venv/bin/python experiments/laion-ivf-rabitq/scale256/delta30/kernel_gate_control.py']}
    dest=OUT/'manifest.json'
    body=json.dumps(data,indent=2)+'\n'
    if dest.exists():
        assert dest.read_text()==body,'Refusing to overwrite frozen experiment manifest'
    else:dest.write_text(body)
    print(dest)
