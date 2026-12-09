from pathlib import Path
P=Path(__file__).resolve().parent
s=(P.parent/'engine.cpp').read_text()
s='#include <fstream>\n#include <stdexcept>\n'+s
s=s[:s.index('extern "C" void pack')]
s=s.replace('void search(', 'void search_trace(').replace('U tracecap,int threads){','U tracecap,int threads,const char* path){\n if(nq!=1)throw std::runtime_error("one query per trace");\n std::ofstream out(path,std::ios::binary);\n auto word=[&](U x){out.write((char*)&x,4);};\n auto vec=[&](const std::vector<U>& a){word(a.size());out.write((const char*)a.data(),a.size()*4);};\n word(0x50474131);word(n);word(d);word(degree);word(L);word(width);word(extra);')
s=s.replace('uint64_t scored=0,', 'std::vector<U> waveids,waveparents;std::vector<float> wavescores;\n  uint64_t scored=0,')
s=s.replace('Pair p{-ip,v};++scored;', 'waveids.push_back(v);wavescores.push_back(ip);\n   Pair p{-ip,v};++scored;')
s=s.replace('std::sort(required.begin(),', 'waveids.clear();wavescores.clear();\n   std::sort(required.begin(),',1)
s=s.replace('for(U v:required)score(v,false);','for(U v:required)score(v,false);\n   U demanded=waveids.size();')
s=s.replace('maxpages=std::max(maxpages,uint64_t(loaded.size()));','maxpages=std::max(maxpages,uint64_t(loaded.size()));\n   word(1);vec(waveparents);vec(required);vec(fresh);vec(waveids);word(demanded);out.write((char*)wavescores.data(),wavescores.size()*4);')
s=s.replace('fetch(need);','waveparents=parents;fetch(need);')
s=s.replace('s[5]=maxpages*4096;','s[5]=maxpages*4096;\n  word(0);out.write((char*)answers,40);out.write((char*)s,48);if(!out)throw std::runtime_error("trace write failed");')
(P/'trace_engine.cpp').write_text(s)
