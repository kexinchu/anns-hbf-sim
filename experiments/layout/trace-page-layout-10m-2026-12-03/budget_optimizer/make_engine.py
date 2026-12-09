from pathlib import Path
p=Path(__file__).resolve().parent
s=(p.parent/'engine.cpp').read_text().replace('#include <cmath>','#include <cmath>\n#include <unordered_map>\n#include <tuple>')
s=s.replace('extern "C" void search(', 'extern "C" void collect(')
s=s.replace('U* answers,double* stats,U* traces,U tracecap,int threads){','U* answers,double* stats,U* traces,U tracecap,int threads,U* pageout,U pagecap,U* propout,U propcap){')
s=s.replace('std::unordered_set<U> seen,expanded,loaded;','U step=0;bool propose=propout&&propcap;\n  std::unordered_map<U,U> born,cause,anchor;std::unordered_map<U,float> ips;std::vector<std::pair<U,U>> expanded_order;std::vector<U> perstep(1,0);\n  std::unordered_set<U> seen,expanded,loaded;')
s=s.replace('Pair p{-ip,v};++scored;extras+=isextra;','Pair p{-ip,v};++scored;extras+=isextra;\n   if(propose){born[v]=step;ips[v]=ip;if(isextra){U a=anchor[inv[v]/cap];auto it=cause.find(a);if(it!=cause.end())cause.emplace(v,it->second);}}')
s=s.replace('if(loaded.insert(page).second)fresh.push_back(page);','if(loaded.insert(page).second){fresh.push_back(page);if(propose)anchor[page]=v;}')
s=s.replace('while(!frontier.empty()){\n   std::vector<U> parents;','while(!frontier.empty()){\n   ++step;perstep.push_back(0);\n   std::vector<U> parents;')
s=s.replace('parents.push_back(p.second);','parents.push_back(p.second);++perstep[step];if(propose)expanded_order.emplace_back(p.second,step);')
s=s.replace('if(w<n&&!seen.count(w))need.push_back(w);','if(w<n&&!seen.count(w)){need.push_back(w);if(propose)cause.emplace(w,v);}')
pos='  double* s=stats+uint64_t(qi)*6;'
insert='''  if(pageout){std::vector<U> pp(loaded.begin(),loaded.end());std::sort(pp.begin(),pp.end());for(U j=0;j<std::min(U(pp.size()),pagecap);j++)pageout[uint64_t(qi)*pagecap+j]=pp[j];}
  if(propose){
   // tuple: sparse-window priority, separation, canonical swap pair.
   std::vector<std::tuple<int,int,U,U>> options;
   for(auto ev:expanded_order){U v=ev.first;U vs=born[v];if(vs<5)continue;U a=v;
    for(U depth=0;depth<10;depth++){auto it=cause.find(a);if(it==cause.end())break;a=it->second;auto bt=born.find(a);if(bt==born.end())break;U as=bt->second;if(as>=vs)break;U gap=vs-as;if(gap>8)break;if(gap<3||as<2)continue;
     U page=inv[a]/cap;if(page==inv[v]/cap)continue;U victim=UINT32_MAX;
     for(U j=page*cap;j<std::min(n,(page+1)*cap);j++){U u=perm[j];if(u==a||u==v)continue;
      if(victim==UINT32_MAX||std::make_tuple(expanded.count(u),ips[u],u)<std::make_tuple(expanded.count(victim),ips[victim],victim))victim=u;
     }
     if(victim==UINT32_MAX)continue;int sparse=0;for(U k=as+1;k<=vs&&k<perstep.size();k++)sparse+=perstep[k]<width;
     options.emplace_back(-sparse,-int(gap),std::min(v,victim),std::max(v,victim));
    }
   }
   std::sort(options.begin(),options.end());std::unordered_set<uint64_t> used;U count=0;
   for(auto op:options){U a=std::get<2>(op),b=std::get<3>(op);uint64_t key=uint64_t(a)*n+b;if(!used.insert(key).second)continue;U* z=propout+(uint64_t(qi)*propcap+count)*4;z[0]=a;z[1]=b;z[2]=-std::get<1>(op);z[3]=-std::get<0>(op);if(++count==propcap)break;}
  }
'''
s=s.replace(pos,insert+pos)
s+='''\nextern "C" void reverse_index(const U* pages,const uint64_t* qo,U nq,const uint64_t* po,U* out,U np){std::vector<uint64_t> cur(po,po+np);for(U q=0;q<nq;q++)for(uint64_t j=qo[q];j<qo[q+1];j++)out[cur[pages[j]]++]=q;}\n'''
(p/'engine_collect.cpp').write_text(s)
