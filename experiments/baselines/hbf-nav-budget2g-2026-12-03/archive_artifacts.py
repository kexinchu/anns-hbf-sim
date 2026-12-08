"""Remote single-worker verified archival; originals are never removed.
Only run after timing clearance. A YIELD_AFTER_FILE marker stops at a file boundary.
"""
import argparse,hashlib,json,os,pathlib,shutil,socket,subprocess,time
P=pathlib.Path
p=argparse.ArgumentParser();p.add_argument('--destination',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
assert socket.gethostname().split('.')[0]=='cloudsys01'
root=P('/dev/shm/hbf-nav-budget2g-kec23008-20261203');home=P('/home/kec23008/hbf-nav-budget2g-2026-12-03');dest=P(a.destination)
assert dest.parent==P('/home/kec23008') and dest.name.startswith('hbf-nav-budget2g-persistent-')
reserve=8<<30

def sha(path):
 h=hashlib.sha256()
 with P(path).open('rb') as f:
  for b in iter(lambda:f.read(16<<20),b''):h.update(b)
 return h.hexdigest()
def fp(path):
 s=path.stat();return [s.st_size,s.st_mtime_ns]
def decomp_sha(path):
 h=hashlib.sha256();size=0
 q=subprocess.Popen(['zstd','-q','-dc',str(path)],stdout=subprocess.PIPE)
 for b in iter(lambda:q.stdout.read(16<<20),b''):h.update(b);size+=len(b)
 assert q.wait()==0,'decompression verification failed'
 return h.hexdigest(),size

def collect():
 selected={}
 def add(path,priority):
  paths=[path] if path.is_file() else sorted(path.rglob('*'))
  for f in paths:
   if not f.is_file() or f.is_symlink() or '__pycache__' in f.parts or f.name.endswith('.partial'):continue
   rel=('scratch/'+str(f.relative_to(root))) if f.is_relative_to(root) else ('home-source/'+str(f.relative_to(home)))
   selected[str(f)]=dict(source=str(f),relative=rel,priority=priority,fingerprint=fp(f))
 add(home,0)  # Already durable, but preserve a versioned source/evidence snapshot.
 for f in root.glob('*.json'):add(f,0)
 for pat in ['cal32m-*','capacity1792-calibrate-*','trained-*','serve-*','profile-*','lfu-*','gt32m_cuvs','native-vmm-tiny-001']:
  for f in root.glob(pat):add(f,0)
 for name in ['native-build-001','native-pq128-001','ivfpq32m-ip-n16384-pq48-001','official-img-shards','cuvs2610-source.tar.gz']:
  add(root/name,1)
 training=root/'shared-ip48-training-001'
 if training.exists():
  assert json.loads((training/'summary.json').read_text())['complete'];add(training,1)
 for pat,priority in [('heldout-trace-l4096-*',2),('training-trace-pq128-*',3)]:
  for f in root.glob(pat):
   if not f.is_dir():continue
   if (f/'summary.json').exists():assert json.loads((f/'summary.json').read_text())['complete']
   elif (f/'training_manifest.json').exists():assert json.loads((f/'training_manifest.json').read_text())['complete']
   elif (f/'complete.json').exists():pass
   else:raise RuntimeError('Trace directory lacks completion evidence: '+str(f))
   add(f,priority)
 for item in selected.values():
  src=P(item['source']);item['compressed']=src.suffix=='.bin' and src.name.startswith('events-')
  item['archive_relative']=item['relative']+('.zst' if item['compressed'] else '')
 return sorted(selected.values(),key=lambda z:(z['priority'],z['fingerprint'][0]>64<<20,z['relative']))

if a.resume:
 plan=json.loads((dest/'plan.json').read_text());assert plan['destination']==str(dest)
else:
 dest.mkdir(exist_ok=False);plan=dict(destination=str(dest),created=time.time(),reserve_bytes=reserve,originals_retained=True,raw_corpus_copied=False,files=collect())
 (dest/'plan.json').write_text(json.dumps(plan,indent=2))
records=[]
if (dest/'journal.jsonl').exists():records=[json.loads(x) for x in (dest/'journal.jsonl').read_text().splitlines() if x]
done={x['source']:x for x in records};expected={}
# Verify known immutable trace and index payload hashes in addition to destination roundtrips.
for pattern in ['heldout-trace-l4096-*/heldout_trace_manifest.json','training-trace-pq128-*/nav_manifest.json','training-trace-pq128-*/trace_manifest.json','training-trace-pq128-*/training_manifest.json']:
 for f in root.glob(pattern):
  obj=json.loads(f.read_text())
  for z in obj.get('files',[]):
   if 'path' in z and 'sha256' in z:expected[z['path']]=z['sha256']
for directory in [root/'native-build-001/graph32',root/'native-build-001/pq64',root/'native-pq128-001/pq128']:
 for z in json.loads((directory/'artifact_manifest.json').read_text())['artifacts']:expected[z['path']]=z['sha256']
expected[str(root/'ivfpq32m-ip-n16384-pq48-001/index.bin')]=json.loads((root/'ivfpq32m-ip-n16384-pq48-001/build.json').read_text())['index_sha256']
for f in (root/'official-img-shards').glob('img_emb_*.json'):expected[str(f.with_suffix('.npy'))]=json.loads(f.read_text())['sha256']
status=dict(complete=False,started=time.time(),destination=str(dest),source_root=str(root),reserve_bytes=reserve,originals_retained=True,scope='Selected completed immutable artifacts; in-progress IP48 endpoint/calibration and future capacity tests are not silently included')
try:
 for item in plan['files']:
  src=P(item['source']);dst=dest/item['archive_relative']
  if str(src) in done:
   assert fp(src)==done[str(src)]['source_fingerprint'] and dst.stat().st_size==done[str(src)]['archive_bytes'];continue
  if (dest/'YIELD_AFTER_FILE').exists():raise InterruptedError('Yielded at file boundary for an exclusive timing window')
  assert fp(src)==item['fingerprint'],'Source changed since plan: '+str(src)
  need=item['fingerprint'][0]+reserve
  assert shutil.disk_usage(dest).free>need,'Durable free space would breach8GiB reserve'
  dst.parent.mkdir(parents=True,exist_ok=True);partial=dst.with_name(dst.name+'.partial')
  assert not dst.exists() and not partial.exists(),'Refuse to overwrite existing archive or partial'
  before=fp(src)
  if item['compressed']:
   original_sha=sha(src)
   subprocess.run(['zstd','-q','-T1','-3',str(src),'-o',str(partial)],check=True)
   restored_sha,restored_bytes=decomp_sha(partial)
   assert restored_sha==original_sha and restored_bytes==before[0],'Compressed roundtrip mismatch'
   target_sha=sha(partial)
  else:
   h=hashlib.sha256()
   with src.open('rb') as inf,partial.open('xb') as outf:
    for block in iter(lambda:inf.read(16<<20),b''):h.update(block);outf.write(block)
    outf.flush();os.fsync(outf.fileno())
   original_sha=h.hexdigest();target_sha=sha(partial);assert target_sha==original_sha
  assert fp(src)==before,'Source changed during archival'
  if str(src) in expected:assert original_sha==expected[str(src)],'Source manifest hash mismatch'
  with partial.open('rb+') as f:os.fsync(f.fileno())
  partial.rename(dst)
  rec=dict(source=str(src),source_fingerprint=before,source_bytes=before[0],source_sha256=original_sha,archive_path=str(dst),archive_bytes=dst.stat().st_size,archive_sha256=target_sha,compression='zstd3_single_thread' if item['compressed'] else 'none',restore_relative=item['relative'],roundtrip_verified=True)
  records.append(rec);done[str(src)]=rec
  with (dest/'journal.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n');f.flush();os.fsync(f.fileno())
  if len(records)%50==0 or before[0]>64<<20:
   progress=dict(files=len(records),total_files=len(plan['files']),archived_bytes=sum(x['archive_bytes'] for x in records),free_bytes=shutil.disk_usage(dest).free,last_source=str(src));(dest/'progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
 status.update(complete=True,finished=time.time(),file_count=len(records),source_bytes=sum(x['source_bytes'] for x in records),archive_bytes=sum(x['archive_bytes'] for x in records),files=records)
except Exception as e:
 status.update(error=repr(e),file_count=len(records),files=records);raise
finally:
 tmp=dest/'manifest.json.partial';tmp.write_text(json.dumps(status,indent=2));tmp.replace(dest/'manifest.json')
