from pathlib import Path
import hashlib,json,tarfile,subprocess
r=Path('/home/kec23008/bc-native-closedloop-20261123');s=r/'staging/pipeann';d=r/'runtimes/pipeann/nav25';idx=Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
a=s/'pipeann-nav25.tar.gz';assert sha(a)=='40b335dbb609f84ed6df99d75f5276382f260ebd64f00524fbf5d2607bc93954'
d.mkdir(exist_ok=True)
with tarfile.open(a) as t:t.extractall(d)
m=json.loads((d/'NAV25_MANIFEST.json').read_text())
for ent in m['files']:assert (d/ent['path']).stat().st_size==ent['bytes'] and sha(d/ent['path'])==ent['sha256']
subprocess.run(['python3',str(s/'create_nav25_variants.py'),str(idx),str(d)],check=True)
out={'deployed':True,'nav_home':str(d),'regular_nav_bytes':sum(x['bytes'] for x in m['files']),'variants':['pq-nav25','rabitq4-nav25','rabitq8-nav25'],'scope':'Home-resident preload files; NVMe raw graph and prior variants unchanged. No01 query run by deploy script.'}
(s/'NAV25_DEPLOYED.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
