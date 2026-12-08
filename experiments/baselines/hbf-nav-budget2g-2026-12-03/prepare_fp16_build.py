"""Remote CPU-only full roundtrip audit and lossless offline-build input."""
import hashlib, json, os, socket, struct, time
from pathlib import Path
import numpy as np
assert socket.gethostname().split('.')[0] == 'cloudsys01'
root = Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
m = json.loads((root / 'dataset32m_manifest.json').read_text())
assert m['complete'] and (m['rows'], m['dim']) == (32000000, 512)
n, d = m['rows'], m['dim']
src = np.memmap(m['base_path'], dtype='<f4', mode='r', offset=8, shape=(n,d))
out = root / 'laion32m.fp16.bin'
tmp = root / 'laion32m.fp16.bin.partial'
report = root / 'fp16_32m_roundtrip.json'
assert not out.exists() and not tmp.exists() and not report.exists()
v = os.statvfs(root)
assert v.f_bavail * v.f_frsize > n*d*2 + (16 << 30)
digest = hashlib.sha256(); start = time.time(); checked = 0
with tmp.open('xb') as f:
    header = struct.pack('<II', n, d); f.write(header); digest.update(header)
    for lo in range(0,n,32768):
        x = np.asarray(src[lo:min(n,lo+32768)])
        h = x.astype('<f2')
        assert np.isfinite(x).all() and np.array_equal(h.astype('<f4'),x), ('Lossy FP16 conversion',lo)
        b = h.tobytes(); f.write(b); digest.update(b); checked += len(x)
    f.flush(); os.fsync(f.fileno())
assert checked == n and tmp.stat().st_size == n*d*2+8
tmp.rename(out)
result = dict(complete=True, rows=n, dim=d, source=m['base_path'], source_sha256=m['base_sha256'],
              output=str(out), output_sha256=digest.hexdigest(), bytes=out.stat().st_size,
              all_values_finite=True, full_roundtrip_exact=True, seconds=time.time()-start,
              scope='Lossless offline-build input only; canonical metric and FP32 rerank unchanged')
report.write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
