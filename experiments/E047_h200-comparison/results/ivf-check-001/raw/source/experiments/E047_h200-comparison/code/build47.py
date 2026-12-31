from record import *
out=Path(sys.argv[1])
G=ROOT/'experiments/E039_gpu-ftl-sg3'
U=ROOT/'experiments/E046_motivation-sg3'
S=G/'results/stable-001/raw/source/src'
INC=ROOT/'build-e039/eventlab-overlay/include'
LIB=ROOT/'build-e039/eventlab/libhbf_eventlab.a'
base=U/'results/wire64-001/raw/clock.cpp'
assert sha(base)==json.loads((base.parents[1]/'run.json').read_text())['raw_sha256'][rel(base)]
s=base.read_text().split('struct Group {')[0]
s=s.replace('    void check(U count', '    std::array<U,4> counters() const {return {any_ps,rx*delivered,senses,cache_hits};}\n    void check(U count')
cpp=out/'driver.cpp'
cpp.write_text('#include <sys/mman.h>\n#include <fcntl.h>\n#include <unistd.h>\n#include <queue>\n'+s+'\n#include "calendar.hpp"\n#include "detail.hpp"\n#include "sweep.hpp"\n')
exe=out/'replay'
cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(S),'-I'+str(INC),'-I'+str(out/'source'/rel(E/'code')),str(cpp),str(LIB),'-o',str(exe)]
subprocess.run(cmd,check=True)
(out/'build.json').write_text(json.dumps(dict(cmd=cmd,hashes={str(f):sha(f) for f in [base,cpp,exe,LIB,*S.glob('*.hpp'),*(f for f in INC.rglob('*') if f.is_file())]}),indent=2))
