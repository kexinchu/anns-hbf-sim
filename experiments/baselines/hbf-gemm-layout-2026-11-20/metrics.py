import csv,json
from pathlib import Path
p=Path('/home/kec23008/hbf-gemm-layout-2026-11-20');files={'accepted_prior':Path('/home/kec23008/hbf-gemm-issue-2026-11-20/cache_raw.csv')}
files.update({name:p/(name+'_raw.csv') for name in ['baseline','overlap','serial','candidate','unroll'] if (p/(name+'_raw.csv')).exists()});out={}
for name,path in files.items():
 r=list(csv.DictReader(path.open()))[-1]
 keys=['gpu__time_duration.sum','smsp__inst_executed.sum','smsp__issue_active.avg.pct_of_peak_sustained_active','sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active','sm__warps_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio','smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio','smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio','smsp__average_warps_issue_stalled_wait_per_issue_active.ratio','smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio']
 d={k:r.get(k) for k in keys};inst=float(r['smsp__inst_executed.sum']);d['distance_ffma_warp_count_from_identical_work']=9646848000;d['non_ffma_warp_instructions']=inst-9646848000;d['distance_ffma_instruction_fraction']=9646848000/inst;out[name]=d
(p/'metrics_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
