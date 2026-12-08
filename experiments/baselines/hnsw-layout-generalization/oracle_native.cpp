#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <vector>
using namespace std;
struct Query { vector<vector<int>> waves; vector<int> earlier, prefix; unordered_map<int,int> position; };
struct Change { int source,target,old_size; };
int read_int(ifstream& f) { int x;f.read(reinterpret_cast<char*>(&x),4);if(!f)throw runtime_error("bad input");return x; }
int main(int argc,char**argv) {
 if(argc!=5)return 1;
 int n=stoi(argv[3]),cap=stoi(argv[4]);if(cap>32)return 2;
 ifstream in(argv[1],ios::binary);int nq=read_int(in);vector<Query> qs(nq);
 vector<tuple<int,int,int,int>> work;
 for(int q=0;q<nq;q++) { int nw=read_int(in);qs[q].waves.resize(nw);
  for(int w=0;w<nw;w++) { int nv=read_int(in);auto& row=qs[q].waves[w];row.resize(nv);
   qs[q].prefix.push_back(qs[q].earlier.size());
   if(nv && !qs[q].earlier.empty())work.emplace_back(nv,-w,q,w);
   for(auto& v:row){v=read_int(in);qs[q].position[v]=w;qs[q].earlier.push_back(v);}
  }
 }
 vector<int> parent(n),size(n,1),seen(n,-1);iota(parent.begin(),parent.end(),0);
 vector<array<int,32>> group(n);for(int v=0;v<n;v++)group[v][0]=v;
 auto root=[&](int v){while(parent[v]!=v)v=parent[v];return v;};
 sort(work.begin(),work.end());int committed=0,stamp=0;
 for(auto [nv,negw,q,w]:work) { auto& query=qs[q];vector<Change> changes;bool success=true;
  for(int v:query.waves[w]) {int target=root(v);bool hit=false;
   for(int j=0;j<size[target];j++){auto it=query.position.find(group[target][j]);if(it!=query.position.end()&&it->second<w){hit=true;break;}}
   if(hit)continue;
   int best=-1,best_size=-1;stamp++;
   for(int i=0;i<query.prefix[w];i++) {int source=root(query.earlier[i]);if(source==target||seen[source]==stamp)continue;seen[source]=stamp;
    if(size[source]+size[target]<=cap &&size[source]>best_size){best=source;best_size=size[source];if(best_size+size[target]==cap)break;}
   }
   if(best<0){success=false;break;}
   changes.push_back({best,target,size[best]});parent[target]=best;
   for(int j=0;j<size[target];j++)group[best][size[best]++]=group[target][j];
  }
  if(success)committed++;else for(auto it=changes.rbegin();it!=changes.rend();it++){parent[it->target]=it->target;size[it->source]=it->old_size;}
 }
 vector<int> occupied,singles,mapping(n,-1);
 for(int v=0;v<n;v++)if(parent[v]==v){if(size[v]>1)occupied.push_back(v);else singles.push_back(v);}
 auto minimum=[&](int v){return *min_element(group[v].begin(),group[v].begin()+size[v]);};
 sort(occupied.begin(),occupied.end(),[&](int a,int b){return make_pair(-size[a],minimum(a))<make_pair(-size[b],minimum(b));});
 int cursor=0,page=0;
 for(int g:occupied){for(int j=0;j<size[g];j++)mapping[group[g][j]]=page;for(int j=size[g];j<cap&&cursor<(int)singles.size();j++)mapping[singles[cursor++]]=page;page++;}
 int tail=0;while(cursor<(int)singles.size()){mapping[singles[cursor++]]=page;if(++tail==cap){page++;tail=0;}}
 if(tail)page++;
 ofstream out(argv[2],ios::binary);out.write(reinterpret_cast<char*>(mapping.data()),mapping.size()*4);
 cerr<<"committed "<<committed<<" considered "<<work.size()<<" pages "<<page<<"\n";
}
