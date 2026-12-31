from record import *
G=ROOT/'experiments/E039_gpu-ftl-sg3'
S=G/'results/stable-001/raw/source/src'
INC=ROOT/'build-e039/eventlab-overlay/include'
LIB=ROOT/'build-e039/eventlab/libhbf_eventlab.a'
BIG=Path('/data/anns-hbf-e046')
def build(out,extra=False):
    big=BIG/out.parent.name
    big.mkdir(exist_ok=False,parents=True)
    pin=json.loads((G/'results/stable-001/run.json').read_text())['raw_sha256']
    sources=[S/n for n in ['anns_sg3_replay.cpp','sg3_profile.hpp','gpu_ftl.hpp','sg3_mailbox.hpp']]
    assert all(sha(f)==pin[rel(f)] for f in sources)
    s=sources[0].read_text()
    for a,b in [('    U host_wait=','    U any_ps=0, wire_end=0, last_start=0;\n    U host_wait='),
        ('        c.link+=rx;', '''        c.link+=rx;
        require(now()>=last_start,"unsorted response intervals");
        last_start=now();
        any_ps+=now()+rx-std::max(wire_end,now());
        wire_end=now()+rx;'''),
        ('        out<<",\\"senses','        require(any_ps>=max_link && any_ps<=rx*delivered,"bad union");\n        out<<",\\"wire_any_ps\\":"<<any_ps;\n        out<<",\\"senses')]:
        assert s.count(a)==1
        s=s.replace(a,b)
    if extra:
        s=s[:s.index('struct Group {')]+(E/'code/rounds.cpp').read_text()
        s=s.replace('    void check(U count', '    std::array<U,4> counters() const {return {any_ps,rx*delivered,senses,cache_hits};}\n    void check(U count')
    cpp=out/'clock.cpp';cpp.write_text(s)
    exe=big/'clock'
    cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=gnu++20','-I'+str(S),'-I'+str(INC),str(cpp),str(LIB),'-o',str(exe)]
    subprocess.run(cmd,check=True)
    (out/'build.json').write_text(json.dumps(dict(cmd=cmd,hashes={str(f):sha(f) for f in [*sources,cpp,exe,LIB,*(f for f in INC.rglob('*') if f.is_file())]}),indent=2))
    return big,exe
