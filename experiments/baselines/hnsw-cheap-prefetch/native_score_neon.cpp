// Native scoring-only measurement on actual 1M code tables and query frontiers.
// No device/HBM timing claim. Clock overhead is separately measured.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <vector>
#include <pthread.h>
#include <arm_neon.h>
extern "C" int set_native_qos(){return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);}
using Clock=std::chrono::steady_clock;
static std::vector<uint8_t> pollution;
static volatile uint64_t pollution_sink=0;
extern "C" void set_flush_mb(int mb){pollution.assign((size_t)mb*1024*1024,1);}
static void flush_cache(){uint64_t x=0;for(size_t i=0;i<pollution.size();i+=64){pollution[i]++;x+=pollution[i];}pollution_sink=x;}
static double us(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
static float native_l2(const float*a,const float*b,int n){float32x4_t acc=vdupq_n_f32(0.f);for(int j=0;j<n;j+=4){float32x4_t d=vsubq_f32(vld1q_f32(a+j),vld1q_f32(b+j));acc=vfmaq_f32(acc,d,d);}return vaddvq_f32(acc);}
struct Entry {float score;int32_t id;};
static bool less_entry(const Entry&a,const Entry&b){return a.score==b.score?a.id<b.id:a.score<b.score;}
extern "C" double timer_overhead(int repeats){std::vector<double> samples(repeats);for(int i=0;i<repeats;i++){auto a=Clock::now();auto b=Clock::now();samples[i]=us(a,b);}std::nth_element(samples.begin(),samples.begin()+repeats/2,samples.end());return samples[repeats/2];}
extern "C" void score_all(int kind,int d,const void*code_ptr,const float*model,const float*scales,const float*mean,const float*coeff,
 const float*queries,int nq,const int64_t*qoff,const int64_t*foff,const int32_t*fids,const int64_t*koff,const int32_t*kids,const float*known_scores,
 int topk,int32_t*out,double*prep_times,double*stage_times,double*query_times,double*score_only_times,int instrument){
 std::vector<float> table(kind!=1?d*256:d);
 std::vector<Entry> entries;entries.reserve(128);
 for(int qi=0;qi<nq;qi++){
  flush_cache();const float*q=queries+qi*128;auto qa=Clock::now();auto pa=Clock::now();
  if(kind!=1){int sub=128/d;for(int j=0;j<d;j++)for(int k=0;k<256;k++){const float*c=model+(j*256+k)*sub;float s=native_l2(q+j*sub,c,sub);table[j*256+k]=(kind==3?coeff[0]*s+coeff[1]*scales[j*256+k]+coeff[2]/d:s+(kind==2?scales[j*256+k]:0));}}
  else{for(int j=0;j<d;j++){float s=0;for(int a=0;a<128;a++)s+=(q[a]-mean[a])*model[j*128+a];table[j]=s;}}
  auto pb=Clock::now();prep_times[qi]=us(pa,pb);
  for(int64_t w=qoff[qi];w<qoff[qi+1];w++){
   auto a=instrument?Clock::now():Clock::time_point{};entries.clear();
   auto score=[&](int32_t id){float s=0;if(kind!=1){const uint8_t*c=(const uint8_t*)code_ptr+(int64_t)id*d;for(int j=0;j<d;j++)s+=table[j*256+c[j]];}
    else{const int8_t*c=(const int8_t*)code_ptr+(int64_t)id*d;for(int j=0;j<d;j++){float z=table[j]-c[j]*scales[j];s+=z*z;}}
    entries.push_back({s,id});};
   for(int64_t z=koff[w];z<koff[w+1];z++){if(kind>=2)entries.push_back({known_scores[z],kids[z]});else score(kids[z]);}
   for(int64_t z=foff[w];z<foff[w+1];z++)score(fids[z]);
   auto b=instrument?Clock::now():Clock::time_point{};if(instrument)score_only_times[w]=us(a,b);
   int count=std::min(topk,(int)entries.size());std::partial_sort(entries.begin(),entries.begin()+count,entries.end(),less_entry);
   for(int k=0;k<topk;k++)out[w*topk+k]=k<count?entries[k].id:-1;
   auto e=instrument?Clock::now():Clock::time_point{};if(instrument)stage_times[w]=us(a,e);
  }
  query_times[qi]=us(qa,Clock::now());
 }
}
// Given preselected candidate parents, measure graph expansion/filter/dedup.
// Shared visited updates are performed outside measured region; no full distances.
extern "C" void graph_all(const int32_t*adj,const uint8_t*upper,int n,int nq,const int64_t*qoff,
 const int64_t*foff,const int32_t*fids,const int32_t*parents,const int64_t*poff,const int32_t*predicted,
 const int32_t*page_map,double*stage_times,uint64_t*checksum){
 std::vector<uint8_t> visited(n,0);std::vector<int32_t> pages;pages.reserve(1024);uint64_t sum=0;
 for(int qi=0;qi<nq;qi++){
  std::fill(visited.begin(),visited.end(),0);flush_cache();
  for(int64_t w=qoff[qi];w<qoff[qi+1];w++){
   if(parents[w]>=0)visited[parents[w]]=1;
   for(int64_t z=foff[w];z<foff[w+1];z++)visited[fids[z]]=1;
   auto a=Clock::now();pages.clear();
   for(int64_t z=poff[w];z<poff[w+1];z++){
    int p=predicted[z];if(p<0)continue;
    const int32_t*row=adj+(int64_t)p*32;
    for(int j=0;j<32;j++){int node=row[j];if(node>=0&&!visited[node]&&!upper[node])pages.push_back(page_map[node]);}
   }
   std::sort(pages.begin(),pages.end());auto e=std::unique(pages.begin(),pages.end());pages.erase(e,pages.end());
   stage_times[w]=us(a,Clock::now());sum+=pages.size();if(!pages.empty())sum+=pages[0];
  }
 }
 *checksum=sum;
}
extern "C" void exact_all(const float*base,const uint8_t*resident,const float*queries,int nq,const int64_t*qoff,
 const int64_t*foff,const int32_t*fids,const int64_t*koff,const int32_t*kids,const float*known_scores,
 int topk,int32_t*out,double*stage_times,double*query_times,int32_t*counts,int instrument,int cap){
 std::vector<Entry> entries;entries.reserve(128);
 for(int qi=0;qi<nq;qi++){
  flush_cache();const float*q=queries+qi*128;auto qa=Clock::now();
  for(int64_t w=qoff[qi];w<qoff[qi+1];w++){
   auto a=instrument?Clock::now():Clock::time_point{};entries.clear();int count_scored=0;
   for(int64_t z=koff[w];z<koff[w+1];z++)entries.push_back({known_scores[z],kids[z]});
   for(int64_t z=foff[w];z<foff[w+1];z++){
    int id=fids[z];if(!resident[id])continue;if(count_scored>=cap)break;count_scored++;
    const float*v=base+(int64_t)id*128;float s=native_l2(q,v,128);
    entries.push_back({s,id});
   }
   int n=std::min(topk,(int)entries.size());std::partial_sort(entries.begin(),entries.begin()+n,entries.end(),less_entry);
   for(int k=0;k<topk;k++)out[w*topk+k]=k<n?entries[k].id:-1;
   counts[w]=count_scored;
   if(instrument)stage_times[w]=us(a,Clock::now());
  }
  query_times[qi]=us(qa,Clock::now());
 }
}
