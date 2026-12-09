"""Offline export; never launches application or CUDA work."""
import ncu_report as n,json
from pathlib import Path
P=Path(__file__).resolve().parent
r=n.load_report(str(P/'scorepaths_source.ncu-rep'));out=[]
for ri in range(r.num_ranges()):
 g=r.range_by_idx(ri)
 for ai in range(g.num_actions()):
  a=g.action_by_idx(ai);pcs={};totals={}
  for name in a.metric_names():
   if not ((name.startswith('smsp__pcsamp_') and '_not_issued' not in name) or name in ['inst_executed','thread_inst_executed_true','memory_l1_wavefronts_shared','memory_l1_wavefronts_shared_ideal','memory_l1_tag_requests_global','memory_l2_theoretical_sectors_global','memory_l2_theoretical_sectors_global_ideal']):continue
   m=a.metric_by_name(name)
   if not m.has_correlation_ids():continue
   c=m.correlation_ids()
   try:totals[name]=m.as_uint64()
   except Exception:continue
   for j in range(m.num_instances()):
    pc=c.as_uint64(j);v=m.as_uint64(j)
    if pc not in pcs:
     si=a.source_info(pc)
     pcs[pc]=dict(pc=hex(pc),file=si.file_name() if si else '',line=si.line() if si else 0,sass=a.sass_by_pc(pc),metrics={})
    pcs[pc]['metrics'][name]=v
  out.append(dict(action=ai,totals=totals,pcs=list(pcs.values())))
(P/'source_pc.json').write_text(json.dumps(out));print('exported',len(out),'actions')
