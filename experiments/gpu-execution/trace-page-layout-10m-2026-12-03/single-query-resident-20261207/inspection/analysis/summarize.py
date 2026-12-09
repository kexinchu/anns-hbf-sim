"""Offline analysis only. Reads existing reports exported via NVIDIA ncu_report API."""
import json,csv,collections,hashlib,html
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent.parent
runs=json.loads((D/'offline_pc_instances.json').read_text())
rows=[]
for r in runs:
 assert sum(x['metrics'].get('smsp__pcsamp_sample_count',0) for x in r['pcs'])==r['totals']['smsp__pcsamp_sample_count']
 assert len({x['pc'] for x in r['pcs']})==len(r['pcs'])
 for x in r['pcs']:
  rows.append(dict(path=['SIMT','Tensor'][r['action']],pc=x['pc'],offset=hex(int(x['pc'],16)-0x7fc6472a7100),file=x['file'],line=x['line'],sass=x['sass'].strip(),**x['metrics']))
with (D/'pc_counters.csv').open('w') as f:
 fields=list(dict.fromkeys(k for x in rows for k in x));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
groups=[('Page copy: line 67',67),('Worker epoch barrier: line 60',60),('Controller wait barrier: line 42',42),('FP32 to FP16: line 70',70),('Tensor matrix packing: line 76',76),('SIMT scoring: line 82',82)]
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="680" viewBox="0 0 1080 680"><rect width="1080" height="680" fill="white"/>', '<style>text{font-family:Arial,sans-serif;fill:#172337} .small{font-size:13px}</style>','<text x="30" y="32" font-size="21">B / query 0: source samples and separate device timing</text>','<text x="30" y="58" class="small">Offline redraw of existing artifacts. Warp samples are NOT wall-time percentages.</text>']
for i,(name,line) in enumerate(groups):
 y=98+i*60;s.append(f'<text x="30" y="{y+12}" font-size="14">{html.escape(name)}</text>')
 for j,r in enumerate(runs):
  n=sum(x['metrics'].get('smsp__pcsamp_sample_count',0) for x in r['pcs'] if x['file'].endswith('resident.cu') and x['line']==line);pct=n/r['totals']['smsp__pcsamp_sample_count']*100
  s.extend([f'<rect x="325" y="{y+j*22}" width="{pct*15}" height="17" fill="{["#2878b5","#e87c24"][j]}"/>',f'<text x="{335+pct*15}" y="{y+j*22+13}" class="small">{n:,} ({pct:.2f}%)</text>'])
s.append('<text x="30" y="480" font-size="17">Separate instrumented correctness pass: sequential controller windows (us)</text>')
ov=json.loads((R/'overlap_full.json').read_text())
for i,tag in enumerate(['simt','tensor']):
 a=next(x for x in ov if tag in x['tag']);y=505+i*55;x0=150
 s.append(f'<text x="30" y="{y+21}" font-size="14">{tag.upper()}</text>')
 for key,c in [('gather_us','#93c5fd'),('worker_window_us','#2878b5'),('merge_us','#e87c24')]:
  w=a[key]*.29;s.append(f'<rect x="{x0}" y="{y}" width="{w}" height="32" fill="{c}"/>');x0+=w
 s.append(f'<text x="150" y="{y+47}" class="small">gather {a["gather_us"]:.1f} / workers {a["worker_window_us"]:.1f} / merge {a["merge_us"]:.1f}; total {a["resident_us"]:.1f}</text>')
s.extend(['<text x="30" y="652" class="small">Top: blue SIMT, orange Tensor. Bottom: worker window includes reads, conversion, scoring and waits; residual omitted.</text>','</svg>'])
(D/'source_hotspots.svg').write_text('\n'.join(s))
lines=['# Source-level profile audit (existing data only)','', 'No kernel edits, GPU launches or new measurements. Representative profile: B / query 0 only.','', '## Unique-PC hotspot table','', 'PC samples are not time. Inlined source views can repeat PCs; this table deduplicates by PC. Function base 0x7fc6472a7100 matches static HMMA offset 0x34d0.','']
for r in runs:
 lines+=['### '+['SIMT','Tensor'][r['action']],'','|Offset|CUDA / header line|SASS|Samples|Long scoreboard|Barrier|','|---|---|---|---:|---:|---:|']
 for x in sorted(r['pcs'],key=lambda x:x['metrics'].get('smsp__pcsamp_sample_count',0),reverse=True)[:24]:
  m=x['metrics'];lines.append(f'|{hex(int(x["pc"],16)-0x7fc6472a7100)}|{Path(x["file"]).name}:{x["line"]}|`{x["sass"].strip()}`|{m.get("smsp__pcsamp_sample_count",0)}|{m.get("smsp__pcsamp_warps_issue_stalled_long_scoreboard",0)}|{m.get("smsp__pcsamp_warps_issue_stalled_barrier",0)}|')
 lines+=['']
lines+=['## Provenance','','- `../resident_source.ncu-rep`: source samples and instruction counters; exported with NVIDIA ncu_report Python API, no profiling invoked.','- `../../overlap_full.json`: separate instrumented correctness pass; overlapping read/pack/score unions must not be added.','- `../../resident_counters_full.ncu-rep`: separate kernel-level hardware counters.','- `../index.html`: original CUPTI event redraw and separate custom timestamps.','- `pc_counters.csv`: all exported unique-PC metrics, including zero-sample executed instructions.','- `source_hotspots.svg`: derived visualization, not an NVIDIA GUI screenshot.','','## Interpretation','','Page-copy line 67 accounts for 31.76% / 30.07% of samples, not elapsed time. STG at +0x2020 consumes R21 from LDG at +0x1fe0: long-scoreboard here reflects the dependency on the load result, not proof of saturated stores.','', 'Worker line 60 waits for thread 0 to observe a new epoch. Controller line 42 waits while thread 0 waits for all workers. Their samples describe inactive participants during useful work elsewhere; eliminating the barrier does not eliminate its prerequisite.','', 'Tensor line 76 adds 2,779,223 warp instructions; source line 82 SIMT has 1,335,412. Entire kernels execute 9,596,552 / 11,293,574 warp instructions. Tensor HMMA executes 29,822 times, matching the prior hardware counter.','', 'Query matrix b repeats the same query in 16 columns. Only c[row*16] is consumed. With at most 12 live vectors per four-page tile, useful matrix multiply work is at most 12*200/(16*16*208)=4.51%; inactive rows lower this. This is an algorithmic arithmetic-usefulness bound, not hardware utilization.','', 'SIMT uses FP16 stored inputs, converts to FP32 and uses FFMA + SHFL reduction. Tensor uses FP16 matrix inputs and FP32 accumulation. Calling SIMT pure FP16 arithmetic is inaccurate.','', 'Candidate merge takes 439.296 / 438.272 us in the separate detailed pass. The stage includes key gathering, full 4096-key radix sorting, writeback and barriers. Source samples undercount its wall-time importance because worker CTAs are sampled at the epoch barrier while the single controller sorts.','', 'Shared wavefront actual minus ideal: SIMT 699,074, Tensor 245,872. SIMT line 82 alone contributes 589,659. This is contrary evidence against a blanket claim that Tensor worsens shared-memory behavior; it does not negate its additional packing work.','', 'The page backend is actual A6000 GDDR6 memory, not physical HBF. There are no dedicated MMU/TLB counters. Source-level evidence is for one query, and cannot establish the same bottleneck distribution for A/Ac/C.','']
(D/'SOURCE_ANALYSIS.md').write_text('\n'.join(lines))
inputs=[D/'offline_pc_instances.json',D.parent/'resident_source.ncu-rep',R/'resident.cu',R/'overlap_full.json']
(D/'analysis_manifest.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},indent=2))
print('Validated sample sums 38238 / 41302; wrote CSV, SVG, Markdown and input hashes.')
