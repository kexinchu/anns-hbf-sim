import subprocess,sys
from common import *
out=Path(sys.argv[1])
base=pinned(M/'results/wire64-001','clock.cpp')
s=base.read_text().split('struct Group {')[0].replace('    void check(U count', '    std::array<U,4> counters() const {return {any_ps,rx*delivered,senses,cache_hits};}\n    void check(U count')
headers=[pinned(C/'results/build-001','source/'+rel(C/'code'/f)) for f in ('calendar.hpp','detail.hpp')]
src=out/'source'/rel(E/'code/driver.hpp')
cpp=out/'driver.cpp';exe=out/'replay'
cpp.write_text('#include <openssl/sha.h>\n#include <iomanip>\n#include <queue>\n'+s+'\n'.join(f.read_text() for f in [*headers,src]))
S=G/'results/stable-001/raw/source/src';INC=ROOT/'build-e039/eventlab-overlay/include'
LIB=ROOT/'build-e039/eventlab/libhbf_eventlab.a'
cmd=['/usr/bin/c++','-O3','-std=gnu++20','-I'+str(S),'-I'+str(INC),str(cpp),str(LIB),'-lcrypto','-o',str(exe)]
subprocess.run(cmd,check=True)
put(out/'build.json',dict(cmd=cmd,hashes={str(f):sha(f) for f in [base,cpp,exe,LIB,*headers,*S.glob('*.hpp'),*(f for f in INC.rglob('*') if f.is_file())]}))
