#!/usr/bin/env python3
"""Read-only snapshot of completed AiSAQ cache lists grouped by exact case settings."""
import argparse,array,hashlib,json,struct
from collections import defaultdict
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
groups=defaultdict(list);snapshots=[]
for root in a.results:
 raw=(root/'rows.jsonl').read_bytes();lines=raw.splitlines(keepends=True);rows=[json.loads(x) for x in lines if x.endswith(b'\n')]
 snapshots.append({'directory':str(root),'rows_snapshot_sha256':hashlib.sha256(raw).hexdigest(),'complete_lines':len(rows),'matrix_complete_at_snapshot':(root/'complete.json').exists()})
 for r in rows:
  if r['family']!='aisaq' or r['exit_code']!=0 or not r.get('summary'):continue
  s=r['summary'];case=r['case'];count=s.get('actual_cache_nodes',0)
  if count==0:continue
  payload=(root/r['id']/'cache-node-ids.bin').read_bytes();digest=hashlib.sha256(payload).hexdigest();assert digest==s['cache_node_ids_sha256']
  n=struct.unpack_from('<Q',payload)[0];ids=array.array('I');ids.frombytes(payload[8:]);assert len(ids)==len(set(ids))==n==count and max(ids)<1000000
  sorted_data=array.array('I',sorted(ids)).tobytes();sethash=hashlib.sha256(sorted_data).hexdigest()
  # Policy semantics/training split are independent of measured tune/test rows.
  settings={'adapter':case['adapter'],'args':case['args']};key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
  groups[key].append({'matrix':str(root),'case_id':r['id'],'policy':s['cache_policy'],'nodes':n,'ordered_sha256':digest,'set_sha256':sethash,'settings':settings})
result=[]
for key,rows in groups.items():
 result.append({'configuration_key':key,'observations':len(rows),'ordered_list_identical':len({x['ordered_sha256'] for x in rows})==1,'selected_set_identical':len({x['set_sha256'] for x in rows})==1,'runs':rows})
report={'complete':True,'snapshots':snapshots,'groups':result,'groups_with_repeats':sum(x['observations']>1 for x in result),'repeated_groups_with_order_difference':sum(x['observations']>1 and not x['ordered_list_identical'] for x in result),'repeated_groups_with_set_difference':sum(x['observations']>1 and not x['selected_set_identical'] for x in result),'scope':'Observed repeatability of completed cache exports only. Policies and training inputs are frozen; lists are regenerated each process and are not preloaded frozen cache artifacts. Identical observed hashes do not prove portability across compiler/library versions or arbitrary thread settings.'}
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='groups'},indent=2))
