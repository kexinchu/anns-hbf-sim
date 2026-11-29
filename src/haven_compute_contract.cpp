#include "haven_compute.hpp"
#include <utility>
#include <iostream>
void check(bool value){if(!value)throw std::runtime_error("compute contract failed");}
int main(){unsigned negatives=0;for(unsigned d:{100u,128u,768u})for(unsigned n=1;n<=1024;++n){uint64_t expected=0;for(unsigned i=0;i<n;++i)for(unsigned x=0;x<d;x+=32)expected+=1000;check(haven_mac32_v1(n,d)==expected);}for(auto [n,d]:{std::pair{0u,128u},{1025u,128u},{~0u,128u},{1u,0u},{1u,129u},{1u,~0u}}){try{haven_mac32_v1(n,d);check(false);}catch(const std::invalid_argument&){++negatives;}}std::cout<<"PASS 3072 workload costs and "<<negatives<<" negative bounds\n";}
