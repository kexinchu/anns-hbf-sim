#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
struct Wave {
    uint16_t counts[256]={};
    uint16_t histogram[128]={};
    int maximum=0;
};
int main(int argc,char**argv){
    if(argc!=5)return 1;
    std::ifstream input(argv[1],std::ios::binary);
    uint32_t nw,np;
    input.read((char*)&nw,4);input.read((char*)&np,4);
    std::vector<std::vector<uint32_t>> visits(np);
    std::vector<Wave>waves(nw);
    std::vector<uint16_t>banks(np);
    std::ifstream initial(argv[2],std::ios::binary);initial.read((char*)banks.data(),np*2);
    for(uint32_t w=0;w<nw;w++){
        uint32_t n;input.read((char*)&n,4);
        for(uint32_t i=0;i<n;i++){
            uint32_t p;input.read((char*)&p,4);
            visits[p].push_back(w);waves[w].counts[banks[p]]++;
        }
        for(auto count:waves[w].counts){
            if(count>=128)return 3;
            waves[w].histogram[count]++;waves[w].maximum=std::max(waves[w].maximum,int(count));
        }
    }
    if(!input || !initial)return 2;
    auto cost=[&](){
        double sum=0;
        for(auto &w:waves){sum+=w.maximum;for(auto n:w.counts)sum+=.0001*n*n;}
        return sum;
    };
    auto change=[&](uint32_t p,uint16_t from,uint16_t to){
        double delta=0;
        for(auto wi:visits[p]){
            auto &w=waves[wi];int old=w.maximum;
            auto a=w.counts[from], b=w.counts[to];
            delta+=.0001*((a-1)*(a-1)+(b+1)*(b+1)-a*a-b*b);
            w.histogram[a]--;w.histogram[a-1]++;w.counts[from]--;
            w.histogram[b]--;w.histogram[b+1]++;w.counts[to]++;
            w.maximum=std::max(w.maximum,int(b+1));
            while(w.maximum&&!w.histogram[w.maximum])w.maximum--;
            delta+=w.maximum-old;
        }
        return delta;
    };
    std::vector<uint32_t>active;
    for(uint32_t p=0;p<np;p++)if(!visits[p].empty())active.push_back(p);
    std::mt19937 rng(113);
    double before=cost(),objective=before;
    uint64_t iterations=std::stoull(argv[4]),accepted=0;
    for(uint64_t i=0;i<iterations;i++){
        uint32_t p=active[rng()%active.size()],q=rng()%np;
        auto a=banks[p],b=banks[q];
        if(a==b)continue;
        double delta=change(p,a,b)+change(q,b,a);
        if(delta< -1e-9){std::swap(banks[p],banks[q]);objective+=delta;accepted++;}
        else{change(q,a,b);change(p,b,a);}
        if((i+1)%500000==0){
            std::string path=std::string(argv[3])+std::to_string(i+1)+".bin";
            std::ofstream out(path,std::ios::binary);out.write((char*)banks.data(),np*2);
            std::cout<<i+1<<" "<<accepted<<" "<<objective<<std::endl;
        }
    }
    std::ofstream out(std::string(argv[3])+"final.bin",std::ios::binary);out.write((char*)banks.data(),np*2);
    std::cout<<"initial "<<before<<" final "<<cost()<<" accepted "<<accepted<<std::endl;
}
