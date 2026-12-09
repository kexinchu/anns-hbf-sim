"""Remote CPU allocation contract after a complete matching training trace."""
import argparse,json,pathlib,hashlib,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
p=argparse.ArgumentParser();p.add_argument('--nav-manifest',type=pathlib.Path,required=True);p.add_argument('--proof',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
n=json.loads(a.nav_manifest.read_text());s=json.loads(a.proof.read_text());assert n['complete'] and n['runtime_gate_passed'] and n['overflow']==0 and n['query_rows']==[0,4096] and n['split']=='training'
assert s['complete'] and s['eligible'] and s['queries']==[4096,4608] and len(s['quality'])>=3 and all(x['recall']>=.965 for x in s['quality'])
params=n['parameters'];c=s['config'];assert all(params[k]==c[k] for k in ['K','R','L','width']);assert params['B']==128 and params['algo'].lower()==c['algo'].lower()=='multi_cta' and c['feed']=='vector'
assert n['identity']['dataset_manifest_sha256'] in s['identity'].values() and n['identity']['pq_artifact_manifest_sha256'] in s['identity'].values()
MiB=1024**2;placement=1536*MiB;reserve=448*MiB;ledger=1984*MiB;physicalreserve=64*MiB
assert s['memory']['shared_device_peak']<=placement+reserve and s['memory']['shared_pinned_host_peak']<=16*1024**3 and s['memory']['physical_sample_delta_from_initial_context']<=2*1024**3
quotas={'code_heavy':(1408,128,0),'nav_heavy':(128,1408,0),'navigation_balanced':(768,768,0),'balanced':(512,512,512),'raw_heavy':(128,128,1280)}
r={'shared_fixed_ledger_verified':True,'identity':n['identity'],'parameters':params,'device_limit_bytes':2*1024**3,'device_ledger_limit_bytes':ledger,'physical_reserve_bytes':physicalreserve,'host_pinned_limit_bytes':16*1024**3,'host_pinned_peak_bytes':s['memory']['shared_pinned_host_peak'],'placement_capacity_bytes':placement,'nonplacement_peak_bytes':reserve,'observed_nonplacement_peak_bytes':s['memory']['shared_device_peak']-placement,'proof_path':str(a.proof.resolve()),'proof_sha256':sha(a.proof),'training_manifest_sha256':sha(a.nav_manifest),'quotas_bytes':{k:dict(zip(['code','graph','raw'],[v*MiB for v in vals])) for k,vals in quotas.items()},'scope':'Matched frozen K/L/B128/vectorfeed observed workspace proof plus conservative448MiB common reserve; every new placement still requires hard runtime ledger/physical guard, not universal workspace certification'}
a.out.write_text(json.dumps(r,indent=2));print(json.dumps({'complete':True,'out':str(a.out),'sha256':sha(a.out)}))
