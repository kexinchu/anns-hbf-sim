#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[];phases=[]
for d in sorted(a.root.glob('tuning-*')):
 if not d.is_dir() or not (d/'rows.jsonl').exists():continue
 phases.append(dict(name=d.name,complete=(d/'complete.json').exists(),progress=json.loads((d/'progress.json').read_text())))
 for line in (d/'rows.jsonl').read_text().splitlines():
  x=json.loads(line);x['phase']=d.name;x['output_path']=str(d/x['id']);rows.append(x)
a.output.write_text(json.dumps(dict(phases=phases,rows=rows),indent=2)+'\n');print(json.dumps(dict(phases=phases,rows=len(rows))))
