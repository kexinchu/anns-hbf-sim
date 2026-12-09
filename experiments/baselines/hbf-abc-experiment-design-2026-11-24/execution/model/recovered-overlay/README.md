# Recovered ABC EventLab overlay

Three older source files differ from the overlay generated at adfda06. They contain the pre-optimization scan/oracle and prior-sense implementation and are preserved here, not applied to the current simulator. Generate the base overlay from that Git revision and replace these three paths; all 214 original snapshot file hashes must match MANIFEST.json. Upstream EventLab is Apache-2.0; project overlay modifications retain project licensing. The snapshot has been reconstructed byte-for-byte; build validation is recorded in the residual audit. No claim is made about historical binary bit identity or GPU timing.

## Reconstruction

Run from the repository root with CMake, a C++ compiler and pinned submodules available. Use a new empty temporary directory, not a historical build directory:

```sh
git submodule update --init --recursive
export HBF_REBUILD_ROOT="$(mktemp -d)"
export HBF_REPOSITORY="$PWD"
mkdir -p "$HBF_REBUILD_ROOT/base"
git archive adfda06b5078a4c9ae853ff1527d54315ac707f7 | tar -x -C "$HBF_REBUILD_ROOT/base"
mkdir -p "$HBF_REBUILD_ROOT/base/vendor"
ln -s "$HBF_REPOSITORY/vendor/EventLab" "$HBF_REBUILD_ROOT/base/vendor/EventLab"
ln -s "$HBF_REPOSITORY/vendor/HBXim" "$HBF_REBUILD_ROOT/base/vendor/HBXim"
cmake -S "$HBF_REBUILD_ROOT/base" -B "$HBF_REBUILD_ROOT/base-build" -DCMAKE_BUILD_TYPE=Debug -DANNS_FCFS_INDEX=CHECK -DANNS_DEVICE_INDEX=CHECK
python3 - <<'PY'
import os, json, shutil, hashlib
from pathlib import Path
root = Path(os.environ['HBF_REBUILD_ROOT'])
delta = Path(os.environ['HBF_REPOSITORY']) / 'experiments/baselines/hbf-abc-experiment-design-2026-11-24/execution/model/recovered-overlay'
out = root / 'abc-source'
shutil.copytree(root / 'base-build/eventlab-overlay', out)
for rel in ['src/host/host_storage.cpp', 'src/runtime/device_driver.cpp', 'include/hbf_eventlab/runtime/device_driver.hpp']:
    shutil.copy2(delta / rel, out / rel)
for row in json.loads((delta / 'MANIFEST.json').read_text())['files']:
    assert hashlib.sha256((out / row['path']).read_bytes()).hexdigest() == row['sha256'], row['path']
print('All 214 historical source hashes match')
PY
cmake -S "$HBF_REBUILD_ROOT/abc-source" -B "$HBF_REBUILD_ROOT/abc-build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$HBF_REBUILD_ROOT/abc-build" -j 4
```

The residual review executed this reconstruction and compiled the resulting snapshot. The temporary build directories are disposable after validation; the manifest and three source files are the durable recovery inputs.
