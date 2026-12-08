from pathlib import Path
P=Path(__file__).resolve().parent;v1=P.parent/'latency-v1'
s=(v1/'replay.cpp').read_text().replace('std::vector<I>parents,required,fresh,ids;','std::vector<I>parents,required,fresh,ids,nav;')
s=s.replace('word(f)==0x50474131','word(f)==0x50474132').replace('t.w.push_back(std::move(w));','w.nav=vec(f);t.w.push_back(std::move(w));')
s=s.replace('std::set<I>loaded,scored;','std::set<I>loaded,scored,admitted;').replace('argc==12,','(argc==12||argc==13),')
s=s.replace('Cost cost;cost.scale=', 'I tile=argc==13?std::stoul(argv[12]):8;need(tile>0&&tile<=U(frames),"score tile exceeds frames");Cost cost;cost.scale=')
s=s.replace('x.scored.count(v),"parent used before read/score"','x.scored.count(v)&&x.admitted.count(v),"parent used before navigation admission"')
s=s.replace('batch.size()<8','batch.size()<tile')
s=s.replace('I merge_n=w.ids.size()+x.t.L;', 'for(I v:w.nav)need(x.scored.count(v)&&!x.admitted.count(v),"navigation distance not ready or duplicate");I merge_n=w.nav.size()+x.t.L;')
s=s.replace('x.merging=false;++x.ep;', 'for(I v:x.t.w[x.ep].nav)need(x.admitted.insert(v).second,"duplicate navigation admission");x.merging=false;++x.ep;')
s=s.replace('need(w.demanded<=w.ids.size(),"demand count");','').replace('w.nav=vec(f);','w.nav=vec(f);need(w.demanded<=w.nav.size(),"navigation demand count");')
s=s.replace('record("merge_start",qi,x.ep,0,0,w.ids.size())','record("merge_start",qi,x.ep,0,0,w.nav.size())').replace('for(I v:x.t.w[x.ep].nav)need(x.admitted.insert(v).second,"duplicate navigation admission");','for(I v:x.t.w[x.ep].nav){need(x.admitted.insert(v).second,"duplicate navigation admission");record("nav_admit",qi,x.ep,inv[v]/3,v);}')
(P/'replay.cpp').write_text(s)
# Retain original scalarFP32 search; only separate computation from navigation.
s=(v1/'trace_engine.cpp').read_text().replace('#include <unordered_set>','#include <unordered_set>\n#include <unordered_map>')
s=s.replace('word(0x50474131)','word(0x50474132)').replace('waveids,waveparents','waveids,waveparents,wavenav').replace('uint64_t scored=0,','std::unordered_map<U,float> distances;\n  uint64_t scored=0,')
a=s.index('  auto score=[&]');b=s.index('  auto fetch=[&]',a)
s=s[:a]+'''  auto compute=[&](U v){
   if(distances.count(v))return distances.at(v);
   float ip=0;const float* a=x+uint64_t(v)*d;const float* q=queries+uint64_t(qi)*d;
   for(U j=0;j<d;j++)ip+=a[j]*q[j];
   distances[v]=ip;waveids.push_back(v);wavescores.push_back(ip);++scored;return ip;
  };
  auto score=[&](U v,bool isextra){
   if(!seen.insert(v).second)return;
   float ip=compute(v);wavenav.push_back(v);Pair p{-ip,v};extras+=isextra;
   if(best.size()<L||p<best.top()){best.push(p);frontier.push(p);if(best.size()>L)best.pop();}
  };
'''+s[b:]
s=s.replace('waveids.clear();wavescores.clear();','waveids.clear();wavescores.clear();wavenav.clear();')
s=s.replace('if(extra){std::sort(fresh.begin()', 'if(extra==1){std::sort(fresh.begin()')
s=s.replace('if(!fresh.empty())++rounds;', '''if(!fresh.empty())++rounds;
   if(extra==2){auto pages=fresh;std::sort(pages.begin(),pages.end());for(U p:pages)for(U j=p*cap;j<std::min(n,(p+1)*cap);j++)compute(perm[j]);}''')
s=s.replace('U demanded=waveids.size();','U demanded=wavenav.size();')
s=s.replace('out.write((char*)wavescores.data(),wavescores.size()*4);','out.write((char*)wavescores.data(),wavescores.size()*4);vec(wavenav);')
s=s.replace('s[3]=extras;','s[3]=extra==2?scored-seen.size():extras;')
s=s.replace('std::ofstream out(path,std::ios::binary);','std::ofstream out;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(path,std::ios::binary);')
(P/'trace_engine.cpp').write_text(s)
s=(v1/'trace_io.py').read_text().replace('int(extra)','int(extra)').replace('0x50474131','0x50474132').replace("scores=get('<f4',len(ids));waves.append", "scores=get('<f4',len(ids));nav=vec();waves.append").replace('scores=scores))','scores=scores,nav=nav))')
(P/'trace_io.py').write_text(s)
