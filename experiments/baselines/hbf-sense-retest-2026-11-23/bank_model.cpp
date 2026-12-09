#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <vector>
struct Slot {uint32_t page=UINT32_MAX; bool pin=false; double age=-1; int chunk=-1;};
struct Request {uint32_t page;int chunk;};
struct Bank {std::array<Slot,2> slots;std::deque<Request> q;bool busy=false;};
struct Event {double t;uint64_t seq;int kind,b,s;bool operator<(const Event&o)const{return t!=o.t?t>o.t:seq>o.seq;}};
struct Model {
 int nb,nc,credit;double tr,transfer,now=0;uint64_t seq=0,senses=0,hits=0,reads=0;
 std::vector<Bank> banks;std::vector<std::deque<std::pair<int,int>>> ready;
 std::vector<int> inflight;std::vector<bool> cbusy;std::vector<uint64_t> pending;
 std::vector<double> done;std::priority_queue<Event> events;
 Model(int b,int c,double r,double bw,int cr):nb(b),nc(c),credit(cr),tr(r),transfer(4096./(bw/1e6/c)),banks(b),ready(c),inflight(c),cbusy(c){}
 void push(double t,int k,int b,int s){events.push({t,++seq,k,b,s});}
 void dispatch(int c){if(cbusy[c]||ready[c].empty())return;auto [b,s]=ready[c].front();ready[c].pop_front();cbusy[c]=true;push(now+transfer,1,b,s);}
 void issue(int b){auto &bk=banks[b];int c=b%nc;
  while(!bk.q.empty()&&!bk.busy&&inflight[c]<credit){
   auto rq=bk.q.front();int s=-1;bool hit=false;
   for(int j=0;j<2;j++)if(bk.slots[j].page==rq.page){if(bk.slots[j].pin)return;s=j;hit=true;break;}
   if(s<0){for(int j=0;j<2;j++)if(!bk.slots[j].pin&&(s<0||bk.slots[j].age<bk.slots[s].age))s=j;}
   if(s<0)return;
   bk.q.pop_front();auto &sl=bk.slots[s];sl.page=rq.page;sl.pin=true;sl.chunk=rq.chunk;++inflight[c];
   if(hit){++hits;ready[c].push_back({b,s});dispatch(c);}else{++senses;bk.busy=true;push(now+tr,0,b,s);}
  }
 }
 void step(){assert(!events.empty());auto e=events.top();events.pop();now=e.t;int b=e.b,c=b%nc;auto &bk=banks[b];auto &sl=bk.slots[e.s];
  if(e.kind==0){bk.busy=false;ready[c].push_back({b,e.s});dispatch(c);issue(b);}
  else {cbusy[c]=false;--inflight[c];sl.pin=false;sl.age=now;assert(pending[sl.chunk]);if(--pending[sl.chunk]==0)done[sl.chunk]=now;
   dispatch(c);issue(b);
   // Additional credit restriction can unblock a different bank in this channel.
   if(credit<2*(nb/nc))for(int bb=c;bb<nb;bb+=nc)if(bb!=b)issue(bb);
  }
 }
 void advance(double t){assert(t+1e-7>=now);while(!events.empty()&&events.top().t<=t)step();now=t;}
 int submit(const uint32_t*p,int n,double t){advance(t);int id=pending.size();pending.push_back(n);done.push_back(n?NAN:t);reads+=n;
  std::vector<int> touched;std::vector<bool> seen(nb);
  for(int i=0;i<n;i++){int b=p[i]%nb;banks[b].q.push_back({p[i],id});if(!seen[b]){seen[b]=true;touched.push_back(b);}}
  for(int b:touched)issue(b);return id;
 }
 double wait(int id){while(pending[id])step();return done[id];}
};
extern "C" {
void* bm_create(int b,int c,double r,double bw,int cr){return new Model(b,c,r,bw,cr);}
void bm_free(void*p){delete (Model*)p;}
int bm_submit(void*p,const uint32_t*pages,int n,double t){return ((Model*)p)->submit(pages,n,t);}
double bm_wait(void*p,int id){return ((Model*)p)->wait(id);}
void bm_stats(void*p,uint64_t*out){auto*m=(Model*)p;out[0]=m->reads;out[1]=m->senses;out[2]=m->hits;}
}
