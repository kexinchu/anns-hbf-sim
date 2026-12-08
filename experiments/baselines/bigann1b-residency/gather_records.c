#include <stdint.h>
#include <stddef.h>
#include <string.h>
void gather_records(const uint8_t *pages, const int64_t *indices, const int64_t *within, uint8_t *out, size_t n) {
    for (size_t i=0;i<n;i++) {
        const size_t first=4096-(size_t)within[i];
        const size_t bytes=first<132?first:132;
        memcpy(out+i*132,pages+(size_t)indices[i]*4096+within[i],bytes);
        if(bytes<132) memcpy(out+i*132+bytes,pages+((size_t)indices[i]+1)*4096,132-bytes);
    }
}
