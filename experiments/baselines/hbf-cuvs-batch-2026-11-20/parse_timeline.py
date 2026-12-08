from pathlib import Path
import sqlite3,json,re,statistics as st,csv
P=Path('/home/kec23008/hbf-cuvs-batch-2026-11-20');db=sqlite3.connect(P/'native_timeline.sqlite');db.row_factory=sqlite3.Row
strings={r['id']:r['value'] for r in db.execute('select * from StringIds')}
ranges=[]
for r in db.execute('select * from NVTX_EVENTS where end is not null'):
 r=dict(r);name=r.get('text') or strings.get(r.get('textId'),'')
 m=re.fullmatch(r'native_B(\d+)_offset(\d+)',name)
 if m:ranges.append(dict(batch=int(m[1]),offset=int(m[2]),start=r['start'],end=r['end'],phases={k:0. for k in ['coarse_gemm','route_topk','prepare_chunks','scan_fused_distance_topk','postprocess','other_kernels']}))
assert len(ranges)==127,len(ranges)
kernel_names={}
for r in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'):
 r=dict(r);name=strings.get(r.get('demangledName'),strings.get(r.get('shortName'),''));dur=(r['end']-r['start'])/1e6
 if 'interleaved_scan_kernel' in name:phase='scan_fused_distance_topk'
 elif 'postprocess_neighbors' in name:phase='postprocess'
 elif 'calc_chunk_indices' in name:phase='prepare_chunks'
 elif 'gemm' in name.lower():phase='coarse_gemm'
 elif 'warpsort' in name or 'select' in name:phase='route_topk'
 else:phase='other_kernels'
 kernel_names[name]=phase
 matches=[x for x in ranges if x['start']<=r['start'] and r['end']<=x['end']]
 assert len(matches)==1,(name,len(matches))
 matches[0]['phases'][phase]+=dur
out=[]
for B in [64,128,256,512,1024,2048,4096]:
 rr=[r for r in ranges if r['batch']==B]
 out.append(dict(batch=B,samples=len(rr),profile_range_ms=st.mean((r['end']-r['start'])/1e6 for r in rr),**{k:st.mean(r['phases'][k] for r in rr) for k in rr[0]['phases']}))
(P/'native_stage_profile.json').write_text(json.dumps(dict(summary=out,ranges=ranges,kernel_phase_mapping=kernel_names),indent=2))
with (P/'native_stage_profile.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(json.dumps(out,indent=2))
