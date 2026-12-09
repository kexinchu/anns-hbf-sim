#pragma once
#include "joint_score.hpp"
#include <random>
#include <set>
#include <tuple>
namespace joint {
struct Limits { uint64_t work=100000000,calls=10000000,passes=100000;U bundles=16,steps=32;uint64_t seed=3819; };
struct Bundle { Move move;U source=0; };
struct Event { Move move;Score before,after;uint64_t affected;bool undo; };
struct Stat {uint64_t generated=0,duplicates=0,noops=0,locked=0,scored=0;};
struct Counters {uint64_t trials=0,commits=0,undos=0,trial_work=0,commit_work=0,undo_work=0,passes=0,kept=0;double generator_seconds=0,precount_seconds=0;std::array<Stat,4> source{};};
inline int type(Move m){return m.x<0?1:m.a<0?0:2;}
inline auto key(Move m){return std::make_tuple(type(m),m.x,m.y,m.a,m.b);}
inline bool equal(Move a,Move b){return key(a)==key(b);}
// Counts the immutable CSR union independently of evaluate's private construction.
inline uint64_t affected_count(const Evaluator&e,Move m){std::vector<U> qs;auto add=[&](U v){for(auto i=e.roff[v];i<e.roff[v+1];++i)qs.push_back(e.rquery[i]);};if(m.x>=0){add(m.x);add(m.y);}if(m.a>=0){for(U v:e.members[m.a])add(v);for(U v:e.members[m.b])add(v);}std::sort(qs.begin(),qs.end());return std::unique(qs.begin(),qs.end())-qs.begin();}
inline Move canonical(const Evaluator&e,Move m){if(m.x>=0&&(m.x==m.y||e.page[m.x]==e.page[m.y]))m.x=m.y=-1;if(m.a>=0&&(m.a==m.b||e.physical[m.a]%256==e.physical[m.b]%256))m.a=m.b=-1;if(m.x>m.y)std::swap(m.x,m.y);if(m.a>m.b)std::swap(m.a,m.b);return m;}
class Control {
public:
 Evaluator&e;const std::vector<std::vector<U>>&queries;const std::vector<U>&base;const std::vector<U>&labels;
 std::vector<std::vector<U>> original;std::vector<U> inverse;std::mt19937_64 rng;Limits lim;char arm;Counters stats;std::vector<Event> events;std::vector<Bundle> sample_bundles;std::vector<bool> ever_records,ever_pages;bool keep_events;
 Control(Evaluator&ev,const std::vector<std::vector<U>>&q,const std::vector<U>&bp,const std::vector<U>&lab,char a,Limits l={},bool trace=false):e(ev),queries(q),base(bp),labels(lab),rng(l.seed),lim(l),arm(a),keep_events(trace){
  if(a!='B'&&a!='C'&&a!='J')throw std::runtime_error("arm");if(bp.size()!=e.page.size()||lab.size()!=bp.size())throw std::runtime_error("aux shape");original.resize(e.physical.size());for(U v=0;v<bp.size();++v){if(bp[v]>=original.size())throw std::runtime_error("base range");original[bp[v]].push_back(v);}for(auto&m:original)if(m.size()!=e.members[0].size())throw std::runtime_error("base occupancy");inverse.resize(e.physical.size());for(U p=0;p<inverse.size();++p)inverse[e.physical[p]]=p;
  if(q.empty())throw std::runtime_error("empty training");for(auto&row:q)if(row.empty())throw std::runtime_error("empty training row");ever_records.resize(e.page.size());ever_pages.resize(e.physical.size());
 }
 U draw(uint64_t n){if(!n)throw std::runtime_error("empty draw");return U(std::uniform_int_distribution<uint64_t>(0,n-1)(rng));}
 Bundle generate(U source){auto start=std::chrono::steady_clock::now();Move m;
  if(source==0){auto&q=queries[draw(queries.size())];m.x=q[draw(q.size())];m.y=q[draw(q.size())];m.a=e.page[m.x];m.b=e.page[m.y];}
  else if(source==1){m.x=draw(e.page.size());U pg=base[m.x];bool right=draw(2);U neighbor=right?std::min(U(original.size()-1),pg+1):(pg?pg-1:0);m.y=original[neighbor][draw(original[neighbor].size())];if(labels[m.x]!=labels[m.y]){std::vector<U> same;for(U v:original[pg])if(labels[v]==labels[m.x])same.push_back(v);m.y=same[draw(same.size())];}m.a=e.page[m.x];m.b=e.page[m.y];}
  else if(source==2){U qi=draw(queries.size());const auto&bl=e.banks[qi];U hi=std::max_element(bl.begin(),bl.end())-bl.begin(),lo=std::min_element(bl.begin(),bl.end())-bl.begin();std::vector<U> candidates;for(U v:queries[qi])if(e.physical[e.page[v]]%256==hi)candidates.push_back(v);m.x=candidates[draw(candidates.size())];uint64_t slots=lo<inverse.size()?1+(inverse.size()-1-lo)/256:0;if(!slots)throw std::runtime_error("minimum bank has no physical slots");U slot=lo+256*draw(slots);m.b=inverse[slot];m.y=e.members[m.b][draw(e.members[m.b].size())];m.a=e.page[m.x];}
  else if(source==3){m.x=draw(e.page.size());m.y=draw(e.page.size());m.a=e.page[m.x];m.b=draw(e.members.size());}else throw std::runtime_error("source");
  ++stats.source[source].generated;stats.generator_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();if(sample_bundles.size()<64)sample_bundles.push_back({m,source});return {m,source};
 }
 Result checked(Move m,bool commit,uint64_t expected,bool undo=false){if(commit){if(m.x>=0){ever_records[m.x]=ever_records[m.y]=true;ever_pages[e.page[m.x]]=ever_pages[e.page[m.y]]=true;}if(m.a>=0){ever_pages[m.a]=ever_pages[m.b]=true;for(U v:e.members[m.a])ever_records[v]=true;for(U v:e.members[m.b])ever_records[v]=true;}}auto r=e.evaluate(m,commit);if(r.affected!=expected)throw std::runtime_error("affected helper mismatch");if(commit){if(m.a>=0){inverse[e.physical[m.a]]=m.a;inverse[e.physical[m.b]]=m.b;}if(undo){++stats.undos;stats.undo_work+=r.affected;}else{++stats.commits;stats.commit_work+=r.affected;}if(keep_events)events.push_back({m,r.before,r.after,r.affected,undo});}else{++stats.trials;stats.trial_work+=r.affected;}return r;}
 // Returns false on budget termination. A complete pool is never partially scored.
 bool pass(const std::vector<Bundle>&pool){std::set<U> recordlocks,banklocks;struct Logged{Move m;uint64_t work;};std::vector<Logged> log;Score best=e.total;size_t bestprefix=0;uint64_t debt=0;bool budget_stop=false;
  for(U step=0;step<lim.steps;++step){struct Candidate{Move m;U source;uint64_t work;};std::vector<Candidate> active;std::set<decltype(key(Move{}))> seen;auto pre=std::chrono::steady_clock::now();
   for(auto bundle:pool){std::vector<Move> raw;if(arm!='B')raw.push_back({bundle.move.x,bundle.move.y,-1,-1});raw.push_back({-1,-1,bundle.move.a,bundle.move.b});if(arm=='J')raw.push_back(bundle.move);
    for(auto m:raw){m=canonical(e,m);auto&s=stats.source[bundle.source];if(m.x<0&&m.a<0){++s.noops;continue;}if(!seen.insert(key(m)).second){++s.duplicates;continue;}if((m.x>=0&&(recordlocks.count(m.x)||recordlocks.count(m.y)))||(m.a>=0&&(banklocks.count(m.a)||banklocks.count(m.b)))){++s.locked;continue;}active.push_back({m,bundle.source,affected_count(e,m)});}
   }
   std::sort(active.begin(),active.end(),[](auto&a,auto&b){return key(a.m)<key(b.m);});uint64_t sum=0,maxwork=0;for(auto&c:active){sum+=c.work;maxwork=std::max(maxwork,c.work);}stats.precount_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-pre).count();if(active.empty())break;
   // debt reserves one inverse per already committed move, even when bestprefix would retain it.
   if(e.affected_queries+sum+2*maxwork+debt>lim.work||e.evaluations+active.size()+2+log.size()>lim.calls){budget_stop=true;break;}
   size_t chosen=0;Score chosen_score;bool first=true;for(size_t j=0;j<active.size();++j){auto&c=active[j];auto r=checked(c.m,false,c.work);++stats.source[c.source].scored;if(first||r.after<chosen_score){first=false;chosen=j;chosen_score=r.after;}}
   auto c=active[chosen];auto r=checked(c.m,true,c.work);if(!(r.after==chosen_score))throw std::runtime_error("stale selected score");log.push_back({c.m,c.work});debt+=c.work;if(c.m.x>=0){recordlocks.insert(c.m.x);recordlocks.insert(c.m.y);}if(c.m.a>=0){banklocks.insert(c.m.a);banklocks.insert(c.m.b);}if(e.total<best){best=e.total;bestprefix=log.size();}
  }
  for(size_t j=log.size();j>bestprefix;--j){auto z=log[j-1];checked(z.m,true,z.work,true);}if(!(e.total==best))throw std::runtime_error("bestprefix restore");if(e.evaluations>lim.calls||e.affected_queries>lim.work)throw std::runtime_error("budget exceeded");stats.kept+=bestprefix;++stats.passes;return !budget_stop;
 }
 void run(){for(uint64_t p=0;p<lim.passes;++p){std::vector<Bundle> pool;for(U j=0;j<lim.bundles;++j)pool.push_back(generate(j%4));if(!pass(pool))break;}}
};
}
