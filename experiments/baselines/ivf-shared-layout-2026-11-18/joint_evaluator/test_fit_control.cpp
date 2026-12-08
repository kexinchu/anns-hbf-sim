#include "fit_control.hpp"
#include <iostream>
#include <unistd.h>
using namespace joint;
static void check(bool ok,const char*s){if(!ok)throw std::runtime_error(s);}
struct Fixture {std::vector<U> p,ph,labels;std::vector<std::vector<U>>q;Fixture():p(1024),ph(512),labels(1024){for(U i=0;i<p.size();++i){p[i]=i/2;labels[i]=i%3;}std::iota(ph.begin(),ph.end(),0);q={{0,2},{4,5},{0,1,2,3,256,512,768},{9,10,11}};}};
int main(){try{char h[256]={};gethostname(h,255);check(std::string(h).rfind("cloudsys01",0)==0,"remote only");Fixture f;Limits l;l.work=1000000;l.calls=100000;l.passes=5;l.steps=8;l.bundles=16;
 // Each source valid; mixed-label original pages must preserve geometric source labels.
 {Evaluator e(f.p,f.ph,f.q,2);Control c(e,f.q,f.p,f.labels,'J',l,true);for(int i=0;i<400;++i){auto b=c.generate(i%4);check(b.move.x>=0&&b.move.y<1024&&b.move.a>=0&&b.move.b<512,"source ranges");if(i%4==1)check(f.labels[b.move.x]==f.labels[b.move.y],"mixed tail geometric fallback");auto n=affected_count(e,b.move);check(e.evaluate(b.move).affected==n,"helper");}}
 // Two coordinates equal one compound, including exact mappings/state.
 {Evaluator a(f.p,f.ph,f.q,2),b(f.p,f.ph,f.q,2);a.evaluate({0,3,-1,-1},true);a.evaluate({-1,-1,0,1},true);b.evaluate({0,3,0,1},true);check(a.page==b.page&&a.physical==b.physical&&a.total==b.total&&a.counts==b.counts,"coordinate compound");}
 // Positive first move, harmful second; preserve earlier best prefix and charge undo.
 {std::vector<std::vector<U>>q={{0,2},{4,5}};Evaluator e(f.p,f.ph,q,2);Control c(e,q,f.p,f.labels,'C',l,true);c.pass({{{0,3,0,0},0},{{4,6,0,0},0}});check(c.stats.commits==2&&c.stats.undos==1&&c.stats.kept==1,"bestprefix lengths");check(e.page[0]==1&&e.page[3]==0&&e.page[4]==2,"bestprefix mapping");bool negative=false;for(auto z:c.events)if(!z.undo&&z.before<z.after)negative=true;check(negative,"negative move disallowed");check(e.affected_queries==c.stats.trial_work+c.stats.commit_work+c.stats.undo_work,"charged work");}
 // Record and bank components of same bundle both execute; independent locks.
 {std::vector<std::vector<U>>q={{0,2}};Evaluator e(f.p,f.ph,q,2);Control c(e,q,f.p,f.labels,'C',l,true);c.pass({{{0,3,0,1},0}});bool r=false,b=false;for(auto z:c.events)if(!z.undo){r|=z.move.x>=0;b|=z.move.a>=0;}check(r&&b,"cross-operation locks");}
 // Boundary: one harmful move needs trial+commit+inverse work/calls.
 {std::vector<std::vector<U>>q={{0,1}};for(U budget=0;budget<=3;++budget){Evaluator e(f.p,f.ph,q,2);Limits bl=l;bl.calls=budget;bl.work=budget;Control c(e,q,f.p,f.labels,'C',bl,true);auto before=e.total;c.pass({{{0,2,0,0},0}});check(e.total==before,"boundary rollback");check(e.evaluations<=budget&&e.affected_queries<=budget,"boundary budget");check(c.stats.commits==(budget==3?1:0),"partial pool scored");}}
 // Pool must be wholly affordable; no favorable-prefix scoring.
 {Evaluator e(f.p,f.ph,f.q,2);Limits bl=l;bl.calls=2;Control c(e,f.q,f.p,f.labels,'J',bl,true);c.pass({{{0,3,0,1},0}});check(e.evaluations==0,"partial pool");}
 for(char arm:std::string("BCJ")){Evaluator a(f.p,f.ph,f.q,2),b(f.p,f.ph,f.q,2);Control ca(a,f.q,f.p,f.labels,arm,l,true),cb(b,f.q,f.p,f.labels,arm,l,true);ca.run();cb.run();check(a.page==b.page&&a.physical==b.physical&&a.total==b.total&&a.evaluations==b.evaluations&&a.affected_queries==b.affected_queries,"deterministic rerun");check(ca.events.size()==cb.events.size(),"event size");for(size_t i=0;i<ca.events.size();++i)check(equal(ca.events[i].move,cb.events[i].move)&&ca.events[i].undo==cb.events[i].undo,"deterministic moves");Evaluator rebuilt(a.page,a.physical,f.q,2);check(rebuilt.total==a.total,"export mapping recompute");if(arm=='B')check(a.page==f.p,"bankonly regrouped");}
 std::cout<<"{\"pass\":true,\"scope\":\"remote control tests only; no fit\",\"sources_checked\":400,\"arms\":\"BCJ\",\"seed\":3819}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
