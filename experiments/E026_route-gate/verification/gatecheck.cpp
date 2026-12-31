// T076. Enumerate every posting in its unmodified order, independently of
// the online region index. Reuse the E025 independent row verifier.
#include "../../E025_shared-page/verification/exact.cpp"
#include <immintrin.h>
#include <array>
struct Hit {
    int prev,tag;
    bool pass[3];
};
struct Remain {
    uint8_t last[4]={};
    void include(int lane,uint8_t end){
        last[lane]=std::max(last[lane],end);
    }
};
extern "C" void gatecheck(int n,int nref,int g,
        const int* pages,const int* pos,const int* post,const int* off,
        const unsigned* head,const uint8_t* active,const uint8_t* eligible,
        const float* q,const float* basis,const float* d2,const Code* code,
        const uint16_t* radii,const uint8_t* first_gate,int64_t* stats,int64_t* local) {
    assert(g>0&&g<250);
    std::vector<int> chain(7500000,-1);
    std::vector<Hit> hits(nref);
    int idx=0;
    for(int i=0;i<64;i++){
        float proj[96];
        for(int d=0;d<96;d++){
            float t[32]={};
            for(int j=0;j<512;j++)t[j%32]=std::fma(q[512*i+j],basis[512*d+j],t[j%32]);
            proj[d]=sum(t);
        }
        const float tau=d2[i*35+9];
        for(int k=0;k<35;k++)if(active[35*i+k]){
            const int h=head[i*35+k],a=off[h],z=off[h+1];
            auto* rec=local+(35*i+k)*5;
            float lo=3.f,hi=-1.f,r=std::sqrt(d2[35*i+k]);
            for(int j=a;j<z;j++){
                float x=_cvtsh_ss(radii[j]);
                lo=std::min(lo,x);
                hi=std::max(hi,x);
            }
            const float gap=std::max(std::max(lo-r,r-hi)-.003f,0.f);
            bool whole=gap*gap<=tau+.0001f;
            int ok=0,near=0;
            for(int j=a;j<z;j++,idx++){
                int id=post[j],p=pos[id],page=p>>2;
                float dr=std::max(0.f,std::fabs(_cvtsh_ss(radii[j])-r)-.003f);
                bool ann=dr*dr<=tau+.0001f,pc=row_test(code[id],proj,tau);
                assert(idx<nref);
                assert(!ann||whole);
                assert(!eligible[idx]||(whole&&ann&&pc));
                hits[idx]={chain[page],(i<<2)|(p&3),{whole,ann,pc}};chain[page]=idx;
                ok+=eligible[idx];near+=ann;
                rec[4]+=pc;
            }
            rec[0]=z-a;rec[1]=ok;rec[2]=whole*(z-a);rec[3]=near;
        }
    }
    assert(idx==nref);
    // For each page, take the greatest surviving cutoff per row over all
    // contributing queries. A query rejected at gate x survives only gates < x.
    int count=0;
    for(int a=0;a<n;a++){
        int page=pages[a];
        assert(chain[page]>=0 && (a==0 || page>pages[a-1]));
        Remain union_at[3][3];
        for(int j=chain[page];j!=-1;j=hits[j].prev){
            int i=hits[j].tag>>2, lane=hits[j].tag&3;
            int group=1+(d2[i*35+9]==0.f);
            for(int x=0;x<3;x++){
                uint8_t until=hits[j].pass[x]?g:first_gate[i];
                union_at[x][group].include(lane,until);
                union_at[x][0].include(lane,until);
            }
            count++;
        }
        for(int x=0;x<3;x++)for(int c=0;c<3;c++){
            auto r=union_at[x][c];
            int high=std::max({r.last[0],r.last[1],r.last[2],r.last[3]});
            for(int k=0;k<high;k++){
                unsigned m=(r.last[0]>k)|((r.last[1]>k)<<1)|((r.last[2]>k)<<2)|((r.last[3]>k)<<3);
                auto* out=stats+(((x*3+c)*g+k)*3);
                out[0]++;out[1]+=__builtin_popcount(m);out[2]+=32-__builtin_clz(m)-__builtin_ctz(m);
            }
        }
    }
    assert(count==nref);
}
