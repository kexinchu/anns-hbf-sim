#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cassert>
#include <unordered_map>
struct Cand{float score;uint32_t id;bool expanded;};
struct State{std::vector<Cand> pool,answer;std::vector<uint64_t> seen,expanded;int rounds=0;};
struct Controller{int B,L,W,mode,r;uint32_t *order,*inverse;std::vector<State> qs;Controller(int b,int l,int w,int m,int rr,uint32_t*o,uint32_t*i):B(b),L(l),W(w),mode(m),r(rr),order(o),inverse(i),qs(b){for(auto&s:qs){s.seen.resize((((m==1||m==2)?156250:10000000)+63)/64);s.expanded.resize((156250+63)/64);}}
 bool fresh(int q,uint32_t id){auto&s=qs[q];uint64_t mask=1ULL<<(id%64);if(s.seen[id/64]&mask)return false;s.seen[id/64]|=mask;return true;}
 void trim(std::vector<Cand>&v,int k){std::sort(v.begin(),v.end(),[](auto&a,auto&b){return a.score>b.score||(a.score==b.score&&a.id<b.id);});if(v.size()>size_t(k))v.resize(k);}
 void result(int q,uint32_t id,float score){auto&v=qs[q].answer;if(v.size()==10&&(score<v.back().score||(score==v.back().score&&id>=v.back().id)))return;for(auto&x:v)if(x.id==id)return;v.push_back({score,id,false});trim(v,10);}
};
extern "C" {
void* create(int b,int l,int w,int m,int r,uint32_t*o,uint32_t*i){return new Controller(b,l,w,m,r,o,i);}void destroy(void*p){delete (Controller*)p;}
int seeds(void*p,int*outq,uint32_t*outid){auto*c=(Controller*)p;int n=0;for(int q=0;q<c->B;q++)for(uint32_t j=0;j<64;j++){uint32_t b=(j*2441+17)%156250;uint32_t id=c->mode==1?b:c->order[b*64];if(c->mode==2||c->fresh(q,id)){outq[n]=q;outid[n++]=id;}}return n;}
void accept(void*p,int n,int*q,uint32_t*id,float*s){auto*c=(Controller*)p;if(c->mode==2){std::vector<std::unordered_map<uint32_t,Cand>> m(c->B);for(int i=0;i<c->B;i++)for(auto&a:c->qs[i].pool)m[i][a.id]=a;for(int j=0;j<n;j++){uint32_t b=c->inverse[id[j]]/64;auto&v=m[q[j]];auto it=v.find(b);if(it==v.end())v[b]={s[j],b,false};else if(!it->second.expanded&&s[j]>it->second.score)it->second.score=s[j];}for(int i=0;i<c->B;i++){auto&v=c->qs[i].pool;v.clear();for(auto&it:m[i])v.push_back(it.second);c->trim(v,c->L);}return;}for(int j=0;j<n;j++){c->qs[q[j]].pool.push_back({s[j],id[j],false});if(c->mode==0)c->result(q[j],id[j],s[j]);}for(auto&x:c->qs)c->trim(x.pool,c->L);}
int expand(void*p,int*outq,uint32_t*outid){auto*c=(Controller*)p;int n=0;for(int q=0;q<c->B;q++){int count=0;for(auto&x:c->qs[q].pool)if(!x.expanded&&count<c->W){x.expanded=true;if(c->mode==1||c->mode==2)c->qs[q].expanded[x.id/64]|=1ULL<<(x.id%64);outq[n]=q;outid[n++]=x.id;++count;}if(count)c->qs[q].rounds++;}return n;}
int block_results(void*p,int n,int*q,uint32_t*bid,float*s,int*outq,uint32_t*outid){auto*c=(Controller*)p;int count=0;for(int j=0;j<n;j++){std::vector<Cand> v;for(int k=0;k<64;k++){uint32_t id=c->order[bid[j]*64+k];float val=s[j*64+k];c->result(q[j],id,val);v.push_back({val,id,false});}c->trim(v,c->r);for(auto&x:v){outq[count]=q[j];outid[count++]=x.id;}}return count;}
int neighbors(void*p,int n,int*q,uint32_t*adj,int*outq,uint32_t*outid){auto*c=(Controller*)p;int count=0;for(int j=0;j<n;j++)for(int k=0;k<64;k++){uint32_t v=adj[j*64+k];if(v>=10000000)continue;if(c->mode==2){uint32_t b=c->inverse[v]/64;if(!(c->qs[q[j]].expanded[b/64]&(1ULL<<(b%64)))){outq[count]=q[j];outid[count++]=v;}continue;}uint32_t id=c->mode==1?c->inverse[v]/64:v;if(c->fresh(q[j],id)){outq[count]=q[j];outid[count++]=id;}}return count;}
void answers(void*p,uint32_t*out,int*rounds){auto*c=(Controller*)p;for(int q=0;q<c->B;q++){rounds[q]=c->qs[q].rounds;for(int j=0;j<10;j++)out[q*10+j]=j<(int)c->qs[q].answer.size()?c->qs[q].answer[j].id:UINT32_MAX;}}
}
extern "C" int final_candidates(void*p,int R,int*outq,uint32_t*outid){auto*c=(Controller*)p;int n=0;for(int q=0;q<c->B;q++)for(int j=0;j<std::min(R,(int)c->qs[q].pool.size());j++){outq[n]=q;outid[n++]=c->qs[q].pool[j].id;}return n;}
extern "C" int extras(void*p,int n,int*q,uint32_t*id,int*outq,uint32_t*outid){auto*c=(Controller*)p;int z=0;for(int j=0;j<n;j++)if(c->fresh(q[j],id[j])){outq[z]=q[j];outid[z++]=id[j];}return z;}
