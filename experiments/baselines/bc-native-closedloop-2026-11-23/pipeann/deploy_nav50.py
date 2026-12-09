from pathlib import Path
import hashlib,json,tarfile,subprocess
r=Path('/home/kec23008/bc-native-closedloop-20261123');s=r/'staging/pipeann';d=r/'runtimes/pipeann/nav50';idx=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
a=s/'pipeann-nav50.tar.gz';assert sha(a)=='57fd1665c06afedd30b51390de99967edb46485f66e2cbfc7f257e1b4c25fb3f'
d.mkdir(exist_ok=True)
with tarfile.open(a) as t:t.extractall(d)
m=json.loads((d/'NAV50_MANIFEST.json').read_text())
for ent in m['files']:assert (d/ent['path']).stat().st_size==ent['bytes'] and sha(d/ent['path'])==ent['sha256']
subprocess.run(['python3',str(s/'create_nav50_variants.py'),str(idx),str(d)],check=True)
out={'deployed':True,'nav_home':str(d),'regular_nav_bytes':sum(x['bytes'] for x in m['files']),'variants':['pq-nav50','rabitq4-nav50','rabitq8-nav50'],'scope':'Home-resident preload files; NVMe raw graph and prior variants unchanged. No01 query run by deploy script.'}
(s/'NAV50_DEPLOYED.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
