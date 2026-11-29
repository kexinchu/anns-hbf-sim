#include "haven_payload.hpp"
#include <iostream>
int main(){HavenPayload p(100,1,{{0,41}});p.deliver(0,0);try{p.compute(0);}catch(const std::exception&){}std::cout<<"partial_scores="<<p.scores[0].size()<<"\n";p.deliver(0,1);try{p.compute(0);std::cout<<"retry=success scores="<<p.scores[0].size()<<"\n";}catch(const std::exception&e){std::cout<<"retry=failed reason="<<e.what()<<"\n";}}
