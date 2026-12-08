#!/usr/bin/env python3
"""Extend a ranked cache-ID prefix from the already frozen full frequencies."""
import argparse,csv,hashlib,json,struct,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--nodes',type=int,required=True);a=p.parse_args()
assert not a.output.exists();start=time.monotonic();doc=json.loads(a.artifact.read_text());assert doc['cache_nodes']<a.nodes<=doc['positive_nodes']
ids=[]
with (a.artifact.parent/'cache-training.csv').open() as f:
 for row in csv.DictReader(f):
  if len(ids)>=a.nodes:break
  assert int(row['rank'])==len(ids) and int(row['visits'])>0;ids.append(int(row['node_id']))
assert len(ids)==a.nodes and len(set(ids))==len(ids)
old=(a.artifact.parent/'cache_ids.bin').read_bytes();assert old[8:]==struct.pack('<'+'I'*doc['cache_nodes'],*ids[:doc['cache_nodes']])
a.output.mkdir(parents=True);raw=struct.pack('<II',0x31434342,a.nodes)+struct.pack('<'+'I'*a.nodes,*ids)
(a.output/'cache_ids.bin').write_bytes(raw)
doc.update(cache_nodes=a.nodes,cache_ids_sha256=hashlib.sha256(raw).hexdigest(),selected_zero_count=0,
 parent_artifact_sha256=hashlib.sha256(a.artifact.read_bytes()).hexdigest(),parent_cache_ids_sha256=hashlib.sha256(old).hexdigest(),
 derivation='Extend exact frozen ranking prefix from full native-training frequency CSV; no new ANN searches.',derivation_wall_seconds=time.monotonic()-start)
(a.output/'cache_artifact.json').write_text(json.dumps(doc,indent=2)+'\n');print(json.dumps(doc,indent=2))
