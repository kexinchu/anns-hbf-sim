"""Reuse immutable, hash-verified prepared trace references for bank sensitivity."""
import pathlib,json,argparse,hashlib,subprocess,socket
assert socket.gethostname().split('.')[0]=='cloudsys01'
p=argparse.ArgumentParser();p.add_argument('--prepared',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--binary',type=pathlib.Path,required=True);p.add_argument('--banks',type=int,nargs='+',required=True);a=p.parse_args()
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
m=json.loads(a.prepared.read_text());assert m['complete'] and m['executed'] and not m['latency_valid'];assert all(x>0 for x in a.banks);a.out.mkdir(exist_ok=False);configs=[]
# Original producer files and generated references are immutable; retain parent
# SHA evidence and additionally require their size/mtime not change during this run.
stat={p:(pathlib.Path(p).stat().st_size,pathlib.Path(p).stat().st_mtime_ns) for p in m['source_hashes']}
for banks in a.banks:
 for old in m['configs']:
  path=pathlib.Path(old['config']);assert sha(path)==old['config_sha256'];lines=path.read_text().splitlines();head=lines[0].split();head[0]=str(banks);lines[0]=' '.join(head);cp=a.out/f'b{banks}-{head[1]}-reset{head[2]}.cfg';op=cp.with_suffix('.result.json');cp.write_text('\n'.join(lines)+'\n');configs.append({'config':str(cp),'config_sha256':sha(cp),'output':str(op)})
out={**m,'executed':False,'configs':configs,'binary_sha256':sha(a.binary),'prepared_parent_manifest':str(a.prepared.resolve()),'prepared_parent_manifest_sha256':sha(a.prepared),'source_verification':'Immutable source SHA checks inherited from completed parent preparation; size/mtime checked before/after this sensitivity run'};(a.out/'manifest.json').write_text(json.dumps(out,indent=2))
for c in configs:
 subprocess.run([str(a.binary),c['config'],c['output']],check=True);c['output_sha256']=sha(c['output'])
assert all((pathlib.Path(p).stat().st_size,pathlib.Path(p).stat().st_mtime_ns)==v for p,v in stat.items())
out['executed']=True;(a.out/'manifest.json').write_text(json.dumps(out,indent=2));print(json.dumps({'complete':True,'manifest':str(a.out/'manifest.json'),'latency_valid':False}))
