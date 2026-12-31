"""Prepare the nested corpus. Keep the saved native per-shard index format."""
import json
import time
import fcntl
import subprocess
import sys
import prepare as prep
from pathlib import Path
ids=json.loads((prep.WORK/'30m.shards.json').read_text())
prep.SHARDS=ids
for i in ids:
    if prep.path(i).exists():continue
    while not (prep.WORK/f'{i:03}.npy').exists(): time.sleep(3)
    print('encoding',i,flush=True)
    with (prep.WORK/'30m.gpu.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run([sys.executable,prep.__file__,'encode',str(i)],check=True)
if not (prep.WORK/'30m.gt.npy').exists(): prep.prepare_exact(30)
print('ready',flush=True)
