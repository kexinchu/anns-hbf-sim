import json,hashlib,collections
from pathlib import Path
P=Path(__file__).resolve().parent;digests={};reads=0
for folder,lat in [('primary0-hard',0),('primary20-hard',20000),('primary0',0),('primary20',20000)]:
 hashes={}
 for line in (P/folder/'traces.jsonl').open():
  w=json.loads(line);key=(w['query'],w['extra'],w['overlap']);h=hashes.setdefault(key,hashlib.sha256())
  assert all(0<=p<3333334 for p in w['pages']);reads+=len(w['pages'])
  h.update(json.dumps([w['parent'],w['expanded'],w['pages']],separators=(',',':')).encode());h.update(b'\n')
 for key,h in hashes.items():digests[(lat,)+key]=h.hexdigest()
mode_pairs=split_pairs=0
for (lat,q,k,o),h in digests.items():
 if lat==0:assert h==digests[20000,q,k,o];mode_pairs+=1
 if k==4 and o==0:assert h==digests[lat,q,k,1];split_pairs+=1
assert mode_pairs==240 and split_pairs==80
out=dict(exact_ordered_trace_mode_pairs=mode_pairs,exact_ordered_trace_split_pairs=split_pairs,checked_page_addresses=reads)
(P/'trace_path_audit.json').write_text(json.dumps(out,indent=2));print(out)
