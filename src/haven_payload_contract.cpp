#include "haven_payload.hpp"
#include <iostream>
#include <functional>
void check(bool x){if(!x)throw std::runtime_error("contract failed");}
int main(){try{
 unsigned rejected=0;auto reject=[&](auto fn){try{fn();}catch(const std::exception&){++rejected;return;}throw std::runtime_error("invalid operation accepted");};
 for(auto [d,e]:std::vector<std::pair<unsigned,unsigned>>{{0,1},{100,8},{~0u,4},{768,1}})reject([&]{HavenPayload p(d,e,{{0}});});
 for(auto ids:std::vector<std::vector<std::vector<unsigned>>>{{},{{}},{{0,0}},{{1024}}})reject([&]{HavenPayload p(100,1,ids);});
 reject([&]{HavenPayload p(100,1,{{0}},std::vector<double>(99));});
 reject([&]{HavenPayload p(100,1,{{0}},std::vector<double>(100,std::numeric_limits<double>::infinity()));});
 reject([&]{HavenPayload p(100,1,{{0}},{},std::vector<unsigned char>(3));});
 HavenPayload p(100,1,{{0,41}});check(!p.drained()); // second vector is on another page.
 reject([&]{p.select(0);});reject([&]{p.release(0);});reject([&]{p.deliver(1,0);});reject([&]{p.deliver(0,2);});
 p.deliver(0,0);reject([&]{p.deliver(0,0);});reject([&]{p.compute(0);});
 check(p.scores[0].empty());check(p.stage[0]==HavenPayload::Stage::Receiving);
 p.deliver(0,1);p.compute(0);check(p.scores[0].size()==2);
 // Scalar independent integer reference, no reconstructed pages.
 for(auto [score,id]:p.scores[0]){unsigned expected=0;for(unsigned x=0;x<100;++x){int d=int((id*7+x*3)%31)-int((17*7+x*3)%31);expected+=d*d;}check(score==expected);}
 reject([&]{p.compute(0);});reject([&]{p.deliver(0,1);});p.select(0);reject([&]{p.select(0);});p.release(0);check(p.drained());reject([&]{p.release(0);});reject([&]{p.compute(0);});
 HavenPayload f(768,4,{{0}});float nan=std::numeric_limits<float>::quiet_NaN();std::memcpy(f.backing.data(),&nan,4);f.deliver(0,0);reject([&]{f.compute(0);});check(f.scores[0].empty());reject([&]{f.compute_candidate(0,0);});check(f.scores[0].empty());
 HavenPayload stream(100,1,{{0,40,41}});
 stream.deliver(0,0);check(stream.candidate_ready(0,0));check(!stream.candidate_ready(0,40));
 reject([&]{stream.compute_candidate(0,40);});check(stream.scores[0].empty());
 stream.compute_candidate(0,0);check(stream.scores[0].size()==1);
 reject([&]{stream.compute_candidate(0,0);});reject([&]{stream.compute_candidate(0,2);});
 reject([&]{stream.compute(0);});reject([&]{stream.select(0);});reject([&]{stream.release(0);});
 stream.deliver(0,1);stream.compute_candidate(0,41);stream.compute_candidate(0,40);
 check(stream.stage[0]==HavenPayload::Stage::Computed);
 for(auto [score,id]:stream.scores[0]){unsigned expected=0;for(unsigned x=0;x<100;++x){int d=int((id*7+x*3)%31)-int((17*7+x*3)%31);expected+=d*d;}check(score==expected);}
 stream.select(0);stream.release(0);check(stream.drained());reject([&]{stream.compute_candidate(0,0);});
 HavenPayload frames(100,1,{{0,40,41}});
 frames.deliver(0,0);check(frames.retire_consumed_pages(0).empty());
 frames.compute_candidate(0,0);check(frames.retire_consumed_pages(0).empty()); // candidate 40 still needs page 0.
 frames.deliver(0,1);frames.compute_candidate(0,40);
 check(frames.retire_consumed_pages(0)==std::vector<unsigned>{0});
 check(frames.retire_consumed_pages(0).empty());
 reject([&]{frames.deliver(0,0);}); // History survives physical page reclamation.
 frames.compute_candidate(0,41);check(frames.retire_consumed_pages(0)==std::vector<unsigned>{1});
 check(frames.fetched[0].empty());frames.select(0);reject([&]{frames.retire_consumed_pages(0);});
 frames.release(0);check(frames.drained());reject([&]{frames.retire_consumed_pages(0);});
 std::cout<<"{\"negative_checks\":"<<rejected<<",\"transactional_retry\":true,\"performance_ready\":false}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
