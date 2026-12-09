from pathlib import Path
root=Path('/home/kec23008/hbf-gemm-async-2026-11-20');src=Path('/home/kec23008/third_party/cutlass-v3.9.2/include/cutlass/gemm/threadblock/mma_pipelined.h').read_text()
for factor in [2,5]:
 p=root/('unroll'+str(factor))/'cutlass/gemm/threadblock/mma_pipelined.h';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(src.replace('CUTLASS_GEMM_LOOP',f'#pragma unroll {factor}'))
