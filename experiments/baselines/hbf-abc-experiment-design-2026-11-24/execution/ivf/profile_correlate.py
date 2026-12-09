import sqlite3,json,collections,sys
from pathlib import Path
p=Path(sys.argv[1]);d=sqlite3.connect(p);d.row_factory=sqlite3.Row
strings=dict(d.execute('select id,value from StringIds'));rs=list(d.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME'));ns=list(d.execute('select * from NVTX_EVENTS where end is not null'));ks=list(d.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'));apis={r['correlationId']:r for r in rs};groups=collections.defaultdict(lambda:dict(count=0,kernel_ns=0));unmatched=0
for k in ks:
 a=apis.get(k['correlationId']);label='UNMATCHED'
 if a:
  wanted={'state_init','coarse_route','parent_route','cached_region_centers','region_child_select','route_feedback','region_feedback','control_feedback','candidate_feedback','result_copy','FUNCTIONAL_H2D','FUNCTIONAL_DESCRIPTOR_H2D','group_center_metadata','LUT','ADC','LOCAL_TOPR_MERGE','raw_rerank','adaptive_gpu_control','control_prepare'}
  ranges=[n for n in ns if (n['text'] or strings.get(n['textId'],'')) in wanted and n['globalTid']==a['globalTid'] and n['start']<=a['start'] and a['start']<n['end']]
  if ranges:
   n=min(ranges,key=lambda n:n['end']-n['start']);label=n['text'] or strings.get(n['textId'],'')
 if label=='UNMATCHED':unmatched+=1
 groups[label]['count']+=1;groups[label]['kernel_ns']+=k['end']-k['start']
out=dict(scope='Full kernel duration attributed by correlationId to runtime API and innermost application same-thread NVTX enclosing API launch start. Kernel execution may extend after NVTX pop. Duration sums not SM utilization or wall-gap decomposition.',kernel_count=len(ks),unmatched=unmatched,groups=dict(groups))
p.with_name(p.stem+'-correlated.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
