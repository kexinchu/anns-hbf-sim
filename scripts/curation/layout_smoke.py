"""Build the frozen CPU layout engine and run its small independent fixtures.

Writes only to a new output directory. Does not run the 10M study or a GPU test.
"""
import argparse,hashlib,json,shutil,subprocess,sys
from pathlib import Path
repo=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
src=repo/'experiments/layout/trace-page-layout-10m-2026-12-03'
hashes={}
for name in ('engine.cpp','runner.py','check_engine.py'):
 f=src/name;hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest();shutil.copy2(f,out/name)
(out/'SOURCE_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
commands=[['c++','-std=c++17','-O2','-shared','-fPIC','engine.cpp','-o','engine.so'],[sys.executable,'-B','check_engine.py']]
for i,cmd in enumerate(commands):
 with (out/f'step-{i}.log').open('w') as log:subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
print((out/'correctness.json').read_text())
