"""Predeclared1792MiB sensitivity from frozen training counts only.
Remote CPU; do not run while exclusive GPU performance tests are active.
"""
import argparse,pathlib,json,hashlib,socket,importlib.util
assert socket.gethostname().split('.')[0]=='cloudsys01'
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--source-manifest',type=pathlib.Path,required=True);p.add_argument('--cal-clearance',type=pathlib.Path,required=True);p.add_argument('--lfu-module',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
s=json.loads(a.source_manifest.read_text());cc=json.loads(a.cal_clearance.read_text());assert s['complete'] and s['query_rows']==[0,4096] and cc['complete'] and cc['quality_budget_clearance'] and cc['query_rows']==[4096,4608] and cc['test_read'] is False
assert sha(a.source_manifest)=='aa7f2e69a51263f089dbcf152606d8cfedbf80c6155818e25fc31f1ae1198658'
assert (s['parameters']['K'],s['parameters']['R'],s['parameters']['L'])==(1024,1024,4096)
MiB=1024**2;capacity=1792*MiB;workspace=192*MiB;ledger=1984*MiB;physicalreserve=64*MiB
observed=max(r['device_peak'] for r in cc['records'])-1536*MiB;assert observed<=workspace and capacity+workspace==ledger and ledger+physicalreserve==2*1024**3
spec=importlib.util.spec_from_file_location('training_lfu',a.lfu_module);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
freq={};ranks={};srcfiles={}
for k in ['code','graph','raw']:
 for suffix in ['_frequency.npy','_frequency_ranking.u32']:
  rel=k+suffix;path=a.source_manifest.parent/rel;expected=s['files'][rel];assert sha(path)==expected['sha256'] and path.stat().st_size==expected['bytes'];srcfiles[str(path.resolve())]=expected['sha256']
 freq[k]=np.load(a.source_manifest.parent/(k+'_frequency.npy'))
 ranks[k]=np.fromfile(a.source_manifest.parent/(k+'_frequency_ranking.u32'),dtype='<u4');assert len(ranks[k])==len(freq[k])
quotas={'code_heavy':(1664,128,0),'nav_heavy':(128,1664,0),'raw_heavy':(128,128,1536)};selected={}
for arm,qs in quotas.items():
 selected[arm]={}
 for k,mib in zip(['code','graph','raw'],qs):
  grain=4096 if k=='raw' else 2*MiB;count=mib*MiB//grain;assert count<=len(ranks[k]);selected[arm][k]=np.sort(ranks[k][:count])
selected['joint_ordinary_greedy']=module.joint(freq,capacity//4096)
a.out.mkdir(exist_ok=False);metrics={};files={}
for arm,sets in selected.items():
 d=a.out/arm;d.mkdir();charged=0;hits={}
 for k,ids in sets.items():
  assert len(np.unique(ids))==len(ids);charged+=len(ids)*(4096 if k=='raw' else 2*MiB);hits[k]=int(freq[k][ids].sum());path=d/(k+'_chunks.u32');ids.astype('<u4').tofile(path);files[str(path.relative_to(a.out))]={'bytes':path.stat().st_size,'sha256':sha(path)}
 assert charged==capacity;metrics[arm]={'charged_placement_bytes':charged,'selected_counts':{k:len(v) for k,v in sets.items()},'training_request_occurrence_hits':hits,'total_training_request_occurrence_hits':sum(hits.values())}
contract={'placement_capacity_bytes':capacity,'provisioned_nonplacement_reserve_bytes':workspace,'observed_1536_six_arm_nonplacement_peak_bytes':observed,'device_ledger_limit_bytes':ledger,'physical_reserve_bytes':physicalreserve,'device_limit_bytes':2*1024**3,'host_pinned_limit_bytes':16*1024**3,'runtime_validation_pending':True,'scope':'Predeclared sensitivity, not test-selected winner. Observed1536 workspace fits192MiB, but every1792 arm must pass its own unchanged workspace/runtime guard. No silent workspace reduction.'}
r={'complete':True,'query_rows':[0,4096],'identity':s['identity'],'parameters':s['parameters'],'representations':s['representations'],'raw_representation':s['raw_representation'],'placement_capacity_bytes':capacity,'nonplacement_peak_bytes':workspace,'physical_reserve_bytes':physicalreserve,'device_ledger_limit_bytes':ledger,'device_limit_bytes':2*1024**3,'metrics':metrics,'files':files,'source_training_counts':srcfiles,'source_manifest_sha256':sha(a.source_manifest),'source_cal_clearance_sha256':sha(a.cal_clearance),'sensitivity_contract':contract,'ranking':s['ranking'],'joint_rule':s['joint_rule'],'scope':'Only frozen original training counts/ranks used; no calibration/test candidate traces or held-out timing winner selection','script_sha256':sha(__file__)}
(a.out/'manifest.json').write_text(json.dumps(r,indent=2));print(json.dumps({'complete':True,'manifest':str(a.out/'manifest.json'),'sha256':sha(a.out/'manifest.json'),'metrics':metrics}))
