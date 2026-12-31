// Expand rank-major short-code predictions into a deduplicated HBF issue list.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int predicted_pages(const int32_t* ids, int batch, bool include_raw, int32_t* pages) {
    constexpr int Short = 512, Final = 256, Hot = 6500000, CodeBase = 7500000;
    const int upper = batch * (Short + (include_raw ? Final : 0));
    int bits = 1;
    while ((1 << bits) < 2 * upper) ++bits;
    const unsigned mask = (1u << bits) - 1;
    thread_local std::vector<int32_t> table;
    table.assign(mask+1,-1);
    int n = 0;
    auto insert = [&](int32_t page) {
        unsigned key = (uint32_t(page) * 2654435761u) >> (32-bits);
        while (table[key] != -1 && table[key] != page) key = (key+1) & mask;
        if (table[key] == -1) {
            table[key] = page;
            pages[n++] = page;
        }
    };
    for (int rank=0; rank<Short; ++rank)
        for (int q=0; q<batch; ++q) {
            const int id=ids[q*Short+rank];
            if (id>=Hot) insert(CodeBase+id/8);
        }
    if (include_raw) {
        for (int rank=0; rank<Final; ++rank)
            for (int q=0; q<batch; ++q) {
                const int id=ids[q*Short+rank];
                if (id>=0) insert(id/4);
            }
    }
    return n;
}
