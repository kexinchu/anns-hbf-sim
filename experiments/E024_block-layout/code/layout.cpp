// E024 T067. All inputs and outputs in native little-endian byte order.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <omp.h>

extern "C" int group_counts(int n,const int64_t* rec,const int* ids,
                             const int* pos,int64_t* totals){
    int bad=0;
    int64_t local[2][7]{};
    #pragma omp parallel for num_threads(2) schedule(static) reduction(|:bad)
    for(int h=0;h<n;h++){
        int count=int(rec[h+1]-rec[h]);
        if(count>4096 || count<0){bad|=1;continue;}
        if(!count)continue;
        int tmp[4096];
        for(int i=0;i<count;i++)tmp[i]=pos[ids[rec[h]+i]];
        std::sort(tmp,tmp+count);
        auto *s=local[omp_get_thread_num()];
        for(int j=0;j<7;j++)s[j]++;
        for(int i=1;i<count;i++){
            int change=tmp[i-1]^tmp[i];
            if(change==0)bad|=2;
            for(int j=0;j<7;j++)s[j]+=(change>>(j+2))!=0;
        }
    }
    for(int j=0;j<7;j++)totals[j]=local[0][j]+local[1][j];
    return bad;
}

static inline __m256d decode(const unsigned char* p){
    return _mm256_cvtps_pd(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}
// FP16 operands are multiples of 2^-24. The total squared norm is small
// enough to accumulate all integer multiples of 2^-48 exactly in FP64.
extern "C" int encode(int lo,int hi,const int64_t* off,const int64_t* rec,
    const unsigned char* img,const int* ids,const unsigned char* heads,
    const unsigned char* radii,uint8_t* bands){
    int bad=0;
    #pragma omp parallel for num_threads(2) schedule(static) reduction(|:bad)
    for(int h=lo;h<hi;h++){
        __m256d head[128];
        for(int c=0;c<128;c++)head[c]=decode(heads+1024*h+8*c);
        const auto* row=img+off[h]*4096;
        for(int64_t i=rec[h];i<rec[h+1];i++,row+=1028){
            int id;
            std::memcpy(&id,row,4);
            if(id!=ids[i])bad|=1;
            double all=0;
            for(int b=0;b<8;b++){
                __m256d s=_mm256_setzero_pd(),t=_mm256_setzero_pd();
                for(int c=b*16;c<b*16+16;c+=2){
                    auto a=_mm256_sub_pd(decode(row+4+8*c),head[c]);
                    auto d=_mm256_sub_pd(decode(row+4+8*c+8),head[c+1]);
                    s=_mm256_fmadd_pd(a,a,s);
                    t=_mm256_fmadd_pd(d,d,t);
                }
                double lane[4];_mm256_storeu_pd(lane,_mm256_add_pd(s,t));
                double r=lane[0]+lane[1]+lane[2]+lane[3];
                if(!(r>=0 && r<4.1)){bad|=2;continue;}
                all+=r;
                int k=std::min(255,int(std::sqrt(r)*256));
                // Check integer bin boundaries in squared space for every row.
                if(k*k>65536*r || (k!=255 && (k+1)*(k+1)<=65536*r))bad|=4;
                bands[8*i+b]=uint8_t(k);
            }
            uint16_t bits;
            std::memcpy(&bits,radii+2*i,2);
            if(!(all<4.1 && std::abs(std::sqrt(all)-_cvtsh_ss(bits))<.003))bad|=8;
        }
    }
    return bad;
}
