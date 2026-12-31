"""Recompute identical search on a second local file mirror, checking prefix parity."""
from pathlib import Path
import json,hashlib,sys,subprocess,shlex,mmap
import numpy as np

out=Path(sys.argv[1])
src=out.parents[1]/"cagra-001/raw"
folder=Path("build/tier30/graph/ace")
other=Path("/data/laion-strict256/30m.f16")
assert other.stat().st_size==30720000000
m=np.load(folder/"dataset_mapping.npy",mmap_mode="r")
def mapped(p,offset):
    f=np.memmap(p,'<f2','r',offset=offset,shape=(30000000,512))
    f._mmap.madvise(mmap.MADV_RANDOM)
    return f
a=mapped(folder/'reordered_dataset.npy',128)
b=mapped(other,0)
# Only sample rows already visited in iteration zero on NVMe1.
with (src/'visits.bin').open('rb') as f:
    rows=np.fromfile(f,dtype='<u4',count=130*1024).reshape(1024,130)[:,2]
assert np.array_equal(a[rows],b[m[rows]])
print('Verified mirror and permutation direction on 1024 fixed seed rows.',flush=True)
prev=json.loads((src/'inputs.json').read_text())
for f,stats in prev.items(): assert Path(f).stat().st_mtime_ns==stats['mtime_ns']
prev[str(other)]={'size':other.stat().st_size,'mtime_ns':other.stat().st_mtime_ns}
(out/'inputs.json').write_text(json.dumps(prev,indent=2)+'\n')
# Only two changes affect data lookup: the original-id vector file has
# no NumPy header, and each graph vertex maps through dataset_mapping.
original=Path(__file__).with_name('cagra_search.cpp')
assert original.read_bytes()==(src/'source'/original.relative_to(Path.cwd())).read_bytes()
code=original.read_text()
def swap(old,new):
    global code
    assert code.count(old)==1
    code=code.replace(old,new)
swap('int fd;', 'int fd; size_t offset;')
swap('size_t bytes): fd(open(path.c_str(),O_RDONLY))', 'size_t bytes, size_t h=128): fd(open(path.c_str(),O_RDONLY)),offset(h)')
swap('bytes+128);','bytes+offset);')
swap('bytes+128,PROT_READ','bytes+offset,PROT_READ')
swap('bytes+128,MADV_RANDOM','bytes+offset,MADV_RANDOM')
swap('ptr+=128;', 'ptr+=offset;')
swap('stride+128;', 'stride+offset;')
swap('x(ace+"reordered_dataset.npy",N*1024ull)',f'x("{other}",N*1024ull,0)')
swap('x.hint(id,1024)','x.hint(map[id],1024)')
swap('x.ptr+size_t(id)*512','x.ptr+size_t(map[id])*512')
(out/'mirror.cpp').write_text(code)
cmd=['g++','-std=c++17','-Wall','-Wextra','-O3','-mavx2','-mf16c','-ffp-contract=off',str(out/'mirror.cpp'),'-o',str(out/'decisions')]
print(shlex.join(cmd),flush=True)
subprocess.run(cmd,check=True)
subprocess.run([str(out/'decisions'),str(out)],check=True)
# Check every answer and expansion from the original through iteration 24.
with (src/'visits.bin').open('rb') as ref:
    for _ in range(25*1024*2):
        ref.seek(4*int.from_bytes(ref.read(4),'little'),1)
    pos=ref.tell()
checks={}
for f,n in [('visits.bin',pos),('answers.bin',25*1024*80)]:
    with (src/f).open('rb') as old,(out/f).open('rb') as new:
        block=old.read(n)
        assert len(block)==n and new.read(n)==block
        checks[f]={'bytes':n,'sha256':hashlib.sha256(block).hexdigest()}
(out/'prefix.json').write_text(json.dumps(checks,indent=2)+'\n')
