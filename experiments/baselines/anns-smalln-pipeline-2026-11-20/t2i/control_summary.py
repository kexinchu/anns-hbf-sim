from pathlib import Path
import json,statistics,collections,subprocess,re,hashlib
p=Path(__file__).parent;d=json.loads((p/'control.json').read_text());g=collections.defaultdict(list)
for r in d['rows']:g[(r['variant'],r['parts'],r['nstreams'])].append(r['wall_ms'])
rows=[dict(variant=k[0],parts=k[1],streams=k[2],mean_ms=statistics.mean(v),median_ms=statistics.median(v),observations=len(v)) for k,v in g.items()]
checks=[]
for suffix in ('smalln','smalln_resources'):
 sections=[]
 for extra in ('','_once'):
  name=f'libcutlass_{suffix}{extra}.so';raw=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(p/name)],text=True);(p/(name+'.sass')).write_text(raw)
  ss={}
  for part in raw.split('Function : ')[1:]:
   symbol=part.splitlines()[0].strip();ss[symbol]='\n'.join(line.strip() for line in part.splitlines()[1:] if '/*' in line or '.headerflags' in line)
  sections.append(ss)
 equal=sections[0]==sections[1];checks.append(dict(resource=suffix,kernel_count=len(sections[0]),all_device_sass_identical=equal,hashes=[{k:hashlib.sha256(v.encode()).hexdigest() for k,v in s.items()} for s in sections]));assert equal
out=dict(complete=d['complete'],rows=rows,device_code_checks=checks);(p/'control_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(rows,indent=2));print('SASS_ALL_IDENTICAL',flush=True)
