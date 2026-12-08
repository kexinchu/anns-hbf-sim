"""Accept a completed official range crop only under exact frozen SHA."""
import os,socket,time,struct,hashlib,json,subprocess,sys
from pathlib import Path
assert socket.gethostname().startswith('cloudsys02')
R=Path('/home/kec23008/ivf-shared-layout-2026-11-18');D=R/'bank_scale_official_crop_v1'
start=time.monotonic()
while Path('/proc/1726719').exists():
 assert b'query.learn.50M.fbin' in Path('/proc/1726719/cmdline').read_bytes()
 assert time.monotonic()-start<1800
 time.sleep(5)
p=D/'query.train.10M.download';assert p.stat().st_size==8000000008
headers=(D/'learn.headers').read_text().lower();assert 'content-range: bytes 0-8000000007/40000000008' in headers
with p.open('r+b') as f:
 original=struct.unpack('<II',f.read(8));assert original==(50000000,200)
 f.seek(0);f.write(struct.pack('<I',10000000));f.flush();os.fsync(f.fileno())
h=hashlib.sha256()
with p.open('rb') as f:
 while b:=f.read(16*1024**2):h.update(b)
actual=h.hexdigest();expected='cc3d543df2fd982e653ec66e43842b668e66125ee586c2edaa9edfeddf47e2a4'
result=dict(complete=actual==expected,source_url='https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/query.learn.50M.fbin',range='0-8000000007',original_header=original,patched_count=10000000,bytes=p.stat().st_size,actual_sha256=actual,expected_sha256=expected,scope='Official first10M crop; only first4bytes rewritten per RoarGraph source')
(D/'learn_verified.json').write_text(json.dumps(result,indent=2));assert result['complete'],'Preserve failed crop; no retry/reselection'
out=p.with_name('query.train.10M.fbin');assert not out.exists();p.rename(out)
print('CROP_VERIFIED',json.dumps(result),flush=True)
subprocess.run([sys.executable,str(R/'rebuild_bank_scale_queries_cloud02.py')],check=True)
