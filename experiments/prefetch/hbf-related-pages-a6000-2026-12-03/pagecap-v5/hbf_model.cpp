#include <vector>
#include <queue>
#include <deque>
#include <algorithm>
#include <tuple>
#include <stdint.h>
using namespace std;
// Pure discrete-event model; no real sleep, no physical HBF claim.
extern "C" double hbf_span(const uint32_t*pages,int n,const int*sizes,const double*compute,int nt,int buffers,double latency,double bw,int qd,int banks){
 using Event=tuple<double,int,int>;
 priority_queue<Event,vector<Event>,greater<Event>> ev;
 vector<double> bank(banks,0);vector<int> returned(nt,0),offset(nt+1,0);for(int i=0;i<nt;i++)offset[i+1]=offset[i]+sizes[i];if(offset[nt]!=n)return -1;
 deque<pair<int,uint32_t>> pending;int active=0,nextissue=0,nextcompute=0;bool computing=false;double link=0,last=0;
 auto addtile=[&](){if(nextissue<nt){int c=nextissue++;for(int j=offset[c];j<offset[c+1];j++)pending.emplace_back(c,pages[j]);}};
 auto issue=[&](double t){while(active<qd&&!pending.empty()){auto [c,p]=pending.front();pending.pop_front();int b=p%banks;double end=max(t,bank[b])+latency;bank[b]=end;ev.emplace(end,0,c);active++;}};
 auto startcompute=[&](double t){if(!computing&&nextcompute<nt&&returned[nextcompute]==sizes[nextcompute]){computing=true;ev.emplace(t+compute[nextcompute],2,nextcompute);}};
 for(int i=0;i<buffers;i++)addtile();issue(0);startcompute(0);
 while(!ev.empty()){
  auto [t,kind,c]=ev.top();ev.pop();last=t;
  if(kind==0){link=max(link,t)+4096/(bw*1000);ev.emplace(link,1,c);}
  else if(kind==1){active--;returned[c]++;startcompute(t);issue(t);}
  else{if(c!=nextcompute)return -2;computing=false;nextcompute++;addtile();issue(t);startcompute(t);}
 }
 if(nextcompute!=nt)return -3;return last;
}
