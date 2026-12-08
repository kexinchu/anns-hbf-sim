import pathlib,hashlib,tarfile,json,os,subprocess
r=pathlib.Path('/home/kec23008/bc-native-closedloop-20261123');s=r/'staging/pipeann';idx=pathlib.Path('/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann');rt=r/'runtimes/pipeann'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
archives=[('pipeann-index-bundle.tar','c191c20b16fca338b6aa66cc4cc04ebbb811b761902c5c9d1eb96175c0e5f48e',idx),('pipeann-runtime-bundle.tar.gz','b3db65ab73b26e95a041dbb1577ec512d2cc7654493f773f63592dd958def723',rt)]
for name,want,dest in archives:
 got=sha(s/name);assert got==want,(name,got)
 with tarfile.open(s/name) as t:
  assert all(not pathlib.Path(m.name).is_absolute() and '..' not in pathlib.Path(m.name).parts for m in t.getmembers())
  t.extractall(dest)
checks=[]
for dest,name in [(idx,'INDEX_MANIFEST.json'),(rt,'RUNTIME_MANIFEST.json')]:
 m=json.loads((dest/name).read_text())
 for ent in m['files']:
  p=dest/ent['path']
  if 'symlink' in ent:
   assert p.is_symlink() and os.readlink(p)==ent['symlink'] and p.resolve().is_relative_to(idx) and p.exists()
  else:assert p.stat().st_size==ent['bytes'] and sha(p)==ent['sha256'],str(p)
 checks.append({'manifest':str(dest/name),'verified_entries':len(m['files'])})
env=dict(os.environ,LD_LIBRARY_PATH=str(rt/'lib'))
ldd=subprocess.check_output(['ldd',str(rt/'search_disk_index_timing')],env=env,text=True);assert 'not found' not in ldd
out={'verified':True,'manifests':checks,'ldd':ldd,'index_regular_bytes':1144207557,'scope':'Authorized public SIFT index/runtime deployment; not benchmark evidence.'}
(s/'DEPLOYED.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
