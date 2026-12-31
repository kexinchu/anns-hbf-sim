#include "media.hpp"
extern "C" Tick isolated(int n,const int* pages,const unsigned char* lanes,
                          const int* test_order){
    RefClock ref(pages,lanes);
    Tick end=0;
    int submitted=0,last=0;
    while(last<n){
        while(submitted<n&&ref.live<QD)ref.issue(end,submitted++);
        end=ref.next();
        int i=ref.event();
        if(i>=0){
            if(test_order)assert(test_order[last]==i);
            ++last;
        }
    }
    assert(!ref.live&&ref.peak==QD&&ref.next()==NEVER&&ref.writes(end)==ref.bytes);
    return end;
}
