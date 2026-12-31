// Independent CPU payload check. Keep the CUDA warp's FP32 FMA and tree order.
#include <immintrin.h>
#include <cstdint>
#include "../code/address.hpp"

extern "C" bool receive(const uint32_t* sq, int start, int end, const int64_t* media,
                        int64_t* slots, unsigned corpus_pages) {
    for (int i=start; i<end; ++i) {
        const auto local=sq[2*i], control=sq[2*i+1];
        if (!hbf32::valid(local,control)) return false;
        const auto addr=hbf32::decode(local,control);
        const auto page=hbf32::global_page(addr);
        if (page>=corpus_pages) return false;
        for (unsigned lane=addr.first_lane; lane<addr.first_lane+addr.width; ++lane)
            slots[4*i+lane]=media[4*page+lane];
    }
    return true;
}

extern "C" bool distances(const uint8_t* image, uint64_t bytes, const int64_t* slots,
                          const int32_t* page_slot, const int32_t* positions, unsigned n,
                          const float* q, float* out) {
    for (unsigned r=0; r<n; ++r) {
        const int pos=positions[r], slot=page_slot[pos/4];
        if (slot<0) return false;
        const int64_t offset=slots[4*slot+(pos%4)];
        if (offset<0 || uint64_t(offset)+1024>bytes) return false;
        __m256 sums[4]={};
        for (int j=0;j<512;j+=32) {
            for (int group=0;group<4;++group) {
                const int col=j+group*8;
                const auto half=_mm_loadu_si128(reinterpret_cast<const __m128i*>(image+offset+2*col));
                const auto d=_mm256_sub_ps(_mm256_cvtph_ps(half),_mm256_loadu_ps(q+col));
                sums[group]=_mm256_fmadd_ps(d,d,sums[group]);
            }
        }
        __m256 half=_mm256_add_ps(_mm256_add_ps(sums[0],sums[2]),_mm256_add_ps(sums[1],sums[3]));
        __m128 four=_mm_add_ps(_mm256_castps256_ps128(half),_mm256_extractf128_ps(half,1));
        __m128 two=_mm_add_ps(four,_mm_movehl_ps(four,four));
        out[r]=_mm_cvtss_f32(_mm_add_ss(two,_mm_shuffle_ps(two,two,0x55)));
    }
    return true;
}
