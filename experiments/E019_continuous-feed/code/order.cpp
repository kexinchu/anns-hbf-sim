#include "controller.hpp"
extern "C" int64_t isolated(int n,const int* pg,int* order){
    Controller c;
    int sent=0,got=0;
    int64_t t=0;
    while(got<n){
        while(sent<n && sent-got<20000){
            c.submit(t,pg[sent],sent);
            sent++;
        }
        t=c.next_time();auto tag=c.step();
        if(tag>=0)order[got++]=tag;
    }
    assert(c.busy(t)==int64_t(n)*4096);
    return t;
}
