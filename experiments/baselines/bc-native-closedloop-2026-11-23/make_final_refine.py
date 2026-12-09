import hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent;rows=json.loads((r/'all_tuning_snapshot.json').read_text())['rows'];ph=['tuning-pagecache-grid-v1','tuning-page-node240-v1','tuning-page-frozen-distinct-v2'];out=[];seen=set()
def add(src,changes,tag):
 c=json.loads(json.dumps(src['case']))
 if c['family']=='aisaq':c['adapter']='aisaq/run_case_cacheplus_v3.py'
 for arg,val in changes.items():c['args'][c['args'].index(arg)+1]=str(val)
 key=hashlib.sha256(json.dumps([c['adapter'],c['args']]).encode()).hexdigest()[:14]
 if key in seen:return
 seen.add(key);c['id']=f'finalgrid-{c["family"]}-{tag}-{key}'
 field={'--L':'L','--width':'width','--mem-L':'mem_L','--use-ratio':'use_ratio'}
 for k,v in changes.items():c['features'][field[k]]=v
 c['features']['parent_source_id']=src['id'];out.append(c)
for family in ['starling','octopus']:
 for T in [1,8]:
  for B in [256,512]:
   for target in [.955,.9925]:
    eligible=[z for z in rows if z['phase'] in ph and z['family']==family and z.get('summary') and z['case']['features']['threads']==T and z['peak_rss_kib']<=B*1024 and z['summary']['recall_at_10']>=target]
    p=max(eligible,key=lambda z:z['summary']['qps']);tag=f'T{T}-B{B}-R{target}'
    for ratio in ([0,.25,.5,.75] if T==8 else [.5]):add(p,{'--use-ratio':ratio},tag)
    add(p,{'--width':8},tag)
    if T==8 and family=='starling':add(p,{'--width':32},tag)
    if T==8 and target>.99:
     for M in [4,32]:add(p,{'--mem-L':M},tag)
    if target<.99 and p['case']['features']['L']==30:
     for L in ([22,25] if family=='starling' else [25,28]):add(p,{'--L':L},tag)
    if target>.99:
     for L in [50,55]:add(p,{'--L':L},tag)
for T in [1,8]:
 for B in [256,512]:
  eligible=[z for z in rows if z['phase']=='tuning-aisaq-cacheplus-compact-v2' and z.get('summary') and z['case']['features']['threads']==T and z['peak_rss_kib']<=B*1024 and z['summary']['recall_at_10']>=.9925]
  p=max(eligible,key=lambda z:z['summary']['qps'])
  for L in [55,60]:add(p,{'--L':L},f'T{T}-B{B}-R99')
(r/'final_refine_v1.json').write_text(json.dumps(dict(phase='last_target_adjacent_controls_v1',split='tune',shuffle_seed=20261203,cases=out),indent=2)+'\n');print(len(out))
