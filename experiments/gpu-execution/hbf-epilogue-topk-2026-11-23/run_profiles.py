from pathlib import Path
import subprocess,os,json
P=Path(__file__).resolve().parent;E=Path('/home/kec23008/miniconda3/envs/gpu-anns');cwd='/home/kec23008/hbf-cutlass-2026-11-19'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',NVIDIA_TF32_OVERRIDE='0',OPENBLAS_NUM_THREADS='8')
cmd=['nsys','profile','--trace=cuda,nvtx','--capture-range=cudaProfilerApi','--capture-range-end=stop','--force-overwrite=true','-o',str(P/'fusion'),str(E/'bin/python'),str(P/'profile_fusion.py')]
with (P/'nsys.log').open('w') as f:subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('NSYS_COMPLETE',flush=True)
subprocess.run(['nsys','export','--type','sqlite','--force-overwrite=true','--output',str(P/'fusion.sqlite'),str(P/'fusion.nsys-rep')],stdout=subprocess.DEVNULL,check=True)
for name,count in [('baseline',4),('fused',3)]:
 cmd=['sudo','-n','env','CUDA_VISIBLE_DEVICES=0','NVIDIA_TF32_OVERRIDE=0','OPENBLAS_NUM_THREADS=8','/usr/local/bin/ncu','--target-processes','all','--kernel-name','regex:cutlass_grouped|official_select|^merge$','--launch-skip',str(count),'--launch-count',str(count),'--section','SpeedOfLight','--section','LaunchStats','--section','Occupancy','--section','SchedulerStats','--metrics','dram__bytes_read.sum,dram__bytes_write.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','--force-overwrite','-o',str(P/name),str(E/'bin/python'),str(P/'profile_fusion.py'),name]
 (P/(name+'_ncu.command')).write_text(repr(cmd))
 with (P/(name+'_ncu.log')).open('w') as f:subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 for page,suffix,extra in [('details','details.txt',[]),('raw','raw.csv',['--csv'])]:
  with (P/(name+'_'+suffix)).open('w') as f:subprocess.run(['ncu','--import',str(P/(name+'.ncu-rep')),'--page',page]+extra,stdout=f,check=True)
 print('NCU_COMPLETE',name,flush=True)
subprocess.run(['python3',str(P/'analyze.py')],stdout=(P/'summary.log').open('w'),check=True)
print('ALL_COMPLETE',flush=True)
