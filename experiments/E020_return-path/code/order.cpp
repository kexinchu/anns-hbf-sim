#include "variable.hpp"
extern "C" int64_t isolated(int n,const int* pages,const unsigned char* mask,int* perm,int full){
    Controller io;
    int ack=0,sent=0;
    int64_t t=0;
    while(ack<n){
        while(sent<n && sent-ack<20000){
            io.submit(t,pages[sent],sent,full?4:__builtin_popcount(mask[sent]));
            ++sent;
        }
        t=io.next_time(); auto tag=io.step();
        if(tag>=0)perm[ack++]=tag;
    }
    return t;
}
