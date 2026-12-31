// Count nonempty (owner list, aligned physical block) directly by last owner.
// Each owner contributes once at each scale, regardless of posting order.
#include <cstdint>
#include <cassert>
#include <vector>
#include <algorithm>
extern "C" void groups(int n,const int* o,const int* ids,const int* old,const int* fresh,int* ans) {
    std::vector<int> seen(7500000);
    int scale=0;
    for (int step=4;step<=256;step*=2,scale++) {
        std::fill(seen.begin(),seen.end(),-1);
        for(int h=0;h<n;h++){
            int sum=0;
            for(int j=o[h];j<o[h+1];j++){
                int g=old[ids[j]]/step;
                if(seen[g]!=h) ++sum;
                seen[g]=h;
            }
            ans[scale*n+h]=sum;
        }
        std::fill(seen.begin(),seen.end(),-1);
        for(int h=0;h<n;h++){
            int sum=0;
            for(int j=o[h];j<o[h+1];j++){
                int g=fresh[ids[j]]/step;
                if(seen[g]!=h) ++sum;
                seen[g]=h;
            }
            ans[(7+scale)*n+h]=sum;
        }
    }
}
