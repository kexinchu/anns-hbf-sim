from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20')
s=Path('/home/kec23008/hbf-gemm-async-2026-11-20/baseline.cu').read_text()
for align in [2,4]:
 t=s.replace('layout::RowMajor,1,float,cutlass::layout::ColumnMajor,1,',f'layout::RowMajor,{align},float,cutlass::layout::ColumnMajor,{align},')
 (p/f'align{align}.cu').write_text(t)
