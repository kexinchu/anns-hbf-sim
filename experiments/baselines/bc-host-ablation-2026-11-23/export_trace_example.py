#!/usr/bin/env python3
"""Readable relative-clock example; all queries remain in raw JSONL."""
import csv,json
from pathlib import Path
p=Path(__file__).resolve().parent
cases=['r1-cfg-f53ddae7d6f6','r1-cfg-106513af8a1a']
out=p/'example-query-timeline.csv';assert not out.exists()
columns=['case','profile_query_row','node','parent','page_offset','bytes','cache_hit','discovered_us','selected_us','submit_call_begin_us','submit_call_end_us','cqe_observed_or_copy_done_us','published_us','consumed_us','neighbor_scoring_end_us']
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
 for name in cases:
  d=p/'evidence/profiles'/name;c=json.loads((d/'configuration.json').read_text());r=json.loads((d/f"native.L{c['L']}.jsonl").read_text().splitlines()[0]);origin=next(e[0] for e in r['host_events'] if e[1]==0)
  born={e[2]:(e[0],e[3]) for e in r['host_events'] if e[1]==1};consumed={e[2]:e[0] for e in r['host_events'] if e[1]==4};ends={e[2]:e[0] for e in r['host_events'] if e[1]==6}
  for node,offset,length,sel,sb,se,cq,pub,hit in r['host_reads']:
   values=[born[node][0],sel,sb,se,cq,pub,consumed.get(node),ends.get(node)]
   row=dict(zip(columns[7:],['' if v is None else (v-origin)/1000 for v in values]));row.update(case=name,profile_query_row=r['query_row'],node=node,parent=born[node][1],page_offset=offset,bytes=length,cache_hit=hit);w.writerow(row)
print(out)
