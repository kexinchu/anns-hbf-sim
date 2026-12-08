"""Hash-bind frozen training layouts for held-out demand evaluation, remote CPU only."""
import json,pathlib,hashlib,argparse,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
p=argparse.ArgumentParser();p.add_argument('--lfu',type=pathlib.Path,required=True);p.add_argument('--contract',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads(a.lfu.read_text());c=json.loads(a.contract.read_text());assert m['complete'] and m['query_rows']==[0,4096];assert m['identity']==c['identity'] and m['parameters']==c['parameters'];assert m['input_manifests'][str(a.contract.resolve())]==sha(a.contract);a.out.mkdir(exist_ok=False)
for arm in m['metrics']:
 files={}
 for k in ['graph','code','raw']:
  path=a.lfu.parent/arm/(k+'_chunks.u32');expected=m['files'][arm+'/'+k+'_chunks.u32'];assert sha(path)==expected['sha256'] and path.stat().st_size==expected['bytes'];files[k]={'path':str(path.resolve()),'sha256':expected['sha256']}
 r={'complete':True,'identity':m['identity'],'parameters':m['parameters'],'training_query_rows':[0,4096],'source_manifest_sha256':sha(a.lfu),'arm':arm,'files':files};(a.out/(arm+'.json')).write_text(json.dumps(r,indent=2))
r={'lfu_manifest_sha256':sha(a.lfu),'legacy_nonplacement_peak_bytes_field_is_provisioned_reserve':True,'provisioned_common_nonplacement_reserve_bytes':c['nonplacement_peak_bytes'],'observed_codeheavy_nonplacement_peak_bytes':c['observed_nonplacement_peak_bytes'],'scope':'Observed qualified codeheavy support only. All other arms require independent runtime guards. Frozen LFU manifest unchanged.'};(a.out/'reserve_semantics.json').write_text(json.dumps(r,indent=2));print(json.dumps({'complete':True,'out':str(a.out)}))
