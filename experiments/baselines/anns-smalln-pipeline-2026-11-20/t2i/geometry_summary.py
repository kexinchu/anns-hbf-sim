from pathlib import Path
import json,statistics,collections
p=Path(__file__).parent;d=json.loads((p/'confirm.json').read_text());groups=collections.defaultdict(list)
for r in d['rows']:
 if r['label'].startswith('cut'):groups[(r['batch'],r['label'])].append(r)
out=[]
for key,rows in groups.items():
 ps=[r['partitions'][0] for r in rows];stages={s:statistics.mean(x['stage_event_envelopes_ms'][s] for x in ps) for s in ps[0]['stage_event_envelopes_ms']}
 out.append(dict(group=key,spec=ps[0]['spec'],shape=ps[0]['shape'],K_tile=8,K_geometry=200,selector_tile=ps[0]['selector_tile'],useful_pair_fraction_of_tile_capacity=sum(r['useful_pairs'] for r in rows)/sum(r['tile_capacity_pairs'] for r in rows),mean_score_bytes=statistics.mean(r['score_bytes'] for r in rows),max_device_allocated_bytes=max(r['device_allocated_bytes'] for r in rows),mean_stage_event_envelopes_ms=stages,mean_wall_ms=statistics.mean(r['wall_ms'] for r in rows)))
(p/'geometry_summary.json').write_text(json.dumps(dict(scope='Tile geometry only, not issued FMA or hardware utilization. Stage CUDA event envelopes include stream execution and any submission gaps, not CUPTI kernel-only sums.',rows=out),indent=2));print(json.dumps(out,indent=2))
