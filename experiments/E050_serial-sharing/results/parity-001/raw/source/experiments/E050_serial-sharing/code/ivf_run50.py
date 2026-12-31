"""Calibrate once under the shared GPU reservation."""
import subprocess,sys
from pathlib import Path
raw=Path(sys.argv[1]);code=Path(__file__).with_name('ivf_plan50.py')
nsys='build/laion-ivf/tools/nsight/opt/nvidia/nsight-systems/2026.5.2/bin/nsys'
for stage in ['plain','profile','check']:
    out=raw/stage;out.mkdir()
    cmd=[sys.executable,'-Bu',code,out,stage]
    if stage=='profile':
        cmd=[nsys,'profile','--sample=none','--cpuctxsw=none','--trace=cuda,nvtx','--cuda-graph-trace=node','--export=sqlite','--stats=false','-o',out/'gpu',*cmd]
    print('exec',*cmd,flush=True)
    subprocess.run(cmd,check=True)
