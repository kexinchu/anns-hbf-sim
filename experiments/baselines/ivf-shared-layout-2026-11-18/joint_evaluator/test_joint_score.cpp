#include "joint_score.hpp"
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
using namespace joint;
static void require(bool x,const char*s){if(!x)throw std::runtime_error(s);}
// Independent oracle: rebuild page sets and resource counts directly from records.
static Score full(const std::vector<U>&p,const std::vector<U>&ph,const std::vector<std::vector<U>>&qq){Score s;for(const auto&q:qq){std::set<U> pages;for(U v:q)pages.insert(p.at(v));int b[256]={},c[16]={};for(U pg:pages){auto bank=ph.at(pg)%256;++b[bank];++c[bank%16];}int bm=0,cm=0;for(int x:b)bm=std::max(bm,x);for(int x:c)cm=std::max(cm,x);s.pages+=pages.size();if(!pages.empty())s.ticks+=std::max(I(16320)*bm+1024,I(16320)+1024*cm);}return s;}
static void apply(std::vector<U>&p,std::vector<U>&ph,Move m){if(m.x>=0)std::swap(p.at(m.x),p.at(m.y));if(m.a>=0)std::swap(ph.at(m.a),ph.at(m.b));}
static uint64_t trials=0;
static void trial(Evaluator&e,const std::vector<std::vector<U>>&qq,Move m,bool commit){auto p=e.page,ph=e.physical;const auto oldpage=e.page,oldphysical=e.physical;const auto oldmembers=e.members;const auto oldcounts=e.counts;const auto oldbanks=e.banks;const auto oldchannels=e.channels;const auto oldroff=e.roff;const auto oldrquery=e.rquery;Score initial=full(p,ph,qq);require(initial==e.total,"pre-state full mismatch");apply(p,ph,m);Score expected=full(p,ph,qq);auto ne=e.evaluations;auto aq=e.affected_queries;auto r=e.evaluate(m,false);require(r.before==initial&&r.after==expected,"trial score mismatch");require(e.total==initial&&full(e.page,e.physical,qq)==initial,"trial mutated state");require(e.page==oldpage&&e.physical==oldphysical&&e.members==oldmembers&&e.counts==oldcounts&&e.banks==oldbanks&&e.channels==oldchannels&&e.roff==oldroff&&e.rquery==oldrquery,"trial changed internal state");require(e.evaluations==ne+1&&e.affected_queries==aq+r.affected,"counters");
 if(commit){auto rr=e.evaluate(m,true);require(rr.after==expected&&e.total==expected,"commit score");require(e.page==p&&e.physical==ph,"commit mappings");Evaluator rebuilt(p,ph,qq,e.members[0].size());require(e.counts==rebuilt.counts&&e.banks==rebuilt.banks&&e.channels==rebuilt.channels,"commit internal arrays");}
 ++trials;
}
int main(){try{char host[256]={};gethostname(host,sizeof(host)-1);require(std::string(host).rfind("cloudsys01",0)==0,"remote cloudsys01 tests only");
 std::vector<U> p(12),ph(6);for(U v=0;v<12;++v)p[v]=v/2;std::iota(ph.begin(),ph.end(),0);std::vector<std::vector<U>> q={{},{0},{0,1},{0,2,4},{1,3,5},{0,1,2,3,4,5,6,7,8,9,10,11},{8,9},{10,11}};Evaluator e(p,ph,q,2);
 for(int x=0;x<12;++x)for(int y=0;y<12;++y)trial(e,q,{x,y,-1,-1},false);
 for(int a=0;a<6;++a)for(int b=0;b<6;++b)trial(e,q,{-1,-1,a,b},false);
 for(int x=0;x<12;++x)for(int y=0;y<12;++y)for(int a=0;a<6;++a)for(int b=0;b<6;++b)trial(e,q,{x,y,a,b},false);
 std::mt19937 rng(3819);p.resize(1200);ph.resize(400);for(U v=0;v<p.size();++v)p[v]=v/3;std::iota(ph.begin(),ph.end(),0);std::shuffle(ph.begin(),ph.end(),rng);q.clear();q.push_back({});q.push_back({1199});for(int i=0;i<48;++i){std::set<U> s;for(int j=0;j<1+i*3;++j)s.insert(rng()%1200);q.emplace_back(s.begin(),s.end());}Evaluator f(p,ph,q,3);
 int samea=-1,sameb=-1;for(int a=0;a<400&&samea<0;++a)for(int b=a+1;b<400;++b)if(ph[a]%256==ph[b]%256){samea=a;sameb=b;break;}require(samea>=0,"same-bank fixture");trial(f,q,{-1,-1,samea,sameb},true);trial(f,q,{samea*3,sameb*3,-1,-1},true);trial(f,q,{0,1,-1,-1},true);
 {std::vector<std::vector<U>> uq={{0},{0,1},{}};Evaluator un({0,0,1,1},{0,1},uq,2);auto res=un.evaluate({2,3,-1,-1});require(res.affected==0&&res.before==res.after,"unseen records");trial(un,uq,{0,2,0,1},true);}
 {std::vector<std::vector<U>> cq={{0},{1},{0,1}};Evaluator cancel({0,1},{0,1},cq,1);auto before=cancel.total;trial(cancel,cq,{0,1,0,1},true);require(cancel.total==before,"compound cancellation");}
 for(int i=0;i<2000;++i){Move m;int mode=i%3;if(mode!=1){m.x=rng()%1200;m.y=rng()%1200;}if(mode!=0){m.a=rng()%400;m.b=rng()%400;}auto oldp=f.page,oldph=f.physical;auto oldscore=f.total;trial(f,q,m,true);if(i%7==0){trial(f,q,m,true);require(f.page==oldp&&f.physical==oldph&&f.total==oldscore,"inverse roundtrip");}}
 bool bad=false;try{f.evaluate({-1,1,-1,-1});}catch(const std::runtime_error&){bad=true;}require(bad,"invalid move accepted");bad=false;try{Evaluator invalid({0,0},{0},{{0,0}},2);}catch(const std::runtime_error&){bad=true;}require(bad,"duplicate query accepted");
 bad=false;try{Evaluator invalid({0,0,1,1},{0,0},{{0}},2);}catch(const std::runtime_error&){bad=true;}require(bad,"invalid physical permutation accepted");bad=false;try{Evaluator invalid({0,0,0,1},{0,1},{{0}},2);}catch(const std::runtime_error&){bad=true;}require(bad,"invalid occupancy accepted");
 std::cout<<"{\"pass\":true,\"exact_trial_state_snapshot_pass\":true,\"invalid_constructor_guards_pass\":true,\"trial_cases\":"<<trials<<",\"random_evaluator_calls\":"<<f.evaluations<<",\"affected_query_evaluations\":"<<f.affected_queries<<",\"evaluation_seconds\":"<<f.evaluation_seconds<<",\"seed\":3819,\"scope\":\"remote CPU tiny delta vs independent full recompute only\"}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
