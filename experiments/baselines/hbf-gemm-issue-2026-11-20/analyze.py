import csv,json,statistics as st
from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-issue-2026-11-20');r=list(csv.DictReader((p/'base_raw.csv').open()))[-1]
keys=[k for k in r if ('inst_executed_pipe_fma' in k and (k.endswith('.sum') or 'per_cycle' in k)) or k in ['gpu__time_duration.sum','sm__cycles_elapsed.avg.per_second','smsp__inst_executed.sum','smsp__issue_active.avg.per_cycle_active']]
out={k:r[k] for k in keys}
flops=617398272000;useful=475681488800;inst=float(r['smsp__inst_executed.sum'].replace(',',''));out.update(issued_tile_flops=flops,useful_flops=useful,estimated_ffma_warp_instructions=flops/64,estimated_ffma_share_of_issued=flops/64/inst,padding_useful_fraction=useful/flops,peak_1410MHz_TF=84*128*2*1.41/1000)
stall={k.split('stalled_')[1].split('_per_issue')[0]:float(v) for k,v in r.items() if 'average_warps_issue_stalled_' in k};total=sum(stall.values());out['warp_cycles_per_issue']=total;out['warp_state_fractions_not_wall_time']={k:v/total for k,v in stall.items()}
cr=list(csv.DictReader((p/'clocks.csv').open()));clocks=[float(x[' clocks.current.sm [MHz]'].split()[0]) for x in cr if int(x[' utilization.gpu [%]'].split()[0])>=90];out['normal_clock_samples_util_ge90']=dict(n=len(clocks),min=min(clocks) if clocks else None,median=st.median(clocks) if clocks else None,max=max(clocks) if clocks else None)
(p/'diagnosis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
