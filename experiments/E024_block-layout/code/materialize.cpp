// Prepare a read-only GPU fixture for the live portions of each static index.
// Source arrays are in the original posting order. The output is physical order.
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <cstring>
extern "C" int materialize(int stride,int nh,const int* heads,const int* off,
        const int* pos,const uint16_t* rad,const uint8_t* band,int* index,
        uint16_t* loc,uint16_t* range,uint8_t* box){
    int row=0,count[7]={},order[4096];
    for(int a=0;a<nh;a++){
        int h=heads[a],start=off[h],n=off[h+1]-start;
        assert(n>0 && n<=4096 && row+n<=stride);
        for(int k=0;k<n;k++)order[k]=start+k;
        std::sort(order,order+n,[&](int i,int j){return pos[i]<pos[j];});
        for(int w=0;w<7;w++){
            int base=w*stride,first=count[w],group=-1,prev=-1;
            for(int k=0;k<n;k++){
                int i=order[k],blk=pos[i]>>(w+2);
                bool init=blk!=prev;
                if(init){prev=blk;group=count[w]++;}
                int id=base+group;
                loc[base+row+k]=uint16_t(group-first);
                uint16_t *r=range+id*2;uint8_t *b=box+id*16;const uint8_t* x=band+i*8;
                if(init){
                    r[0]=r[1]=rad[i];std::memcpy(b,x,8);std::memcpy(b+8,x,8);
                } else {
                    r[0]=std::min(r[0],rad[i]);r[1]=std::max(r[1],rad[i]);
                    for(int j=0;j<8;j++){
                        b[j]=std::min(b[j],x[j]);b[8+j]=std::max(b[8+j],x[j]);
                    }
                }
            }
            int *ix=index+(w*111727+h)*4;
            ix[0]=base+first;ix[1]=count[w]-first;ix[2]=base+row;ix[3]=n;
        }
        row+=n;
    }
    return row;
}
