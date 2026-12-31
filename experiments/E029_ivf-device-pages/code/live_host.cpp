// Strong host control. The caller preallocates both radix buffers and pinned outputs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

extern "C" int plan_host(const std::int64_t* ids, int n, int width, int hot, int base,
                         int rows, int epoch, std::uint64_t* scratch, int* slots,
                         int* descriptors) {
    if (!ids || !scratch || !slots || !descriptors || n < 1 || n > 2048 ||
        (width != 4 && width != 8) || hot < 0 || rows < hot || base < 0 || epoch <= 0)
        return -1;
    const auto last = std::int64_t(base) + (std::int64_t(rows) - 1) / width;
    if (last >= (1 << 24)) return -2;

    auto* input = scratch;
    auto* output = scratch + n;
    int used = 0;
    for (int i = 0; i < n; ++i) {
        const auto id = ids[i];
        if (id < 0 || id >= rows) return -3;
        if (id < hot) {
            slots[i] = 0;
            continue;
        }
        const auto page = static_cast<std::uint64_t>(base + id / width);
        input[used++] = (page << 32) | (std::uint32_t(i) << 3) | std::uint32_t(id % width);
    }
    // Sort the 24-bit address in three stable passes. Low bits retain the original slot/row.
    for (int shift = 32; shift <= 48; shift += 8) {
        std::array<int, 256> buckets{};
        for (int i = 0; i < used; ++i) ++buckets[(input[i] >> shift) & 255];
        int end = 0;
        for (auto& b : buckets) {
            const int count = b;
            b = end;
            end += count;
        }
        for (int i = 0; i < used; ++i) output[buckets[(input[i] >> shift) & 255]++] = input[i];
        std::swap(input, output);
    }
    int count = 0;
    int previous = -1;
    for (int i = 0; i < used; ++i) {
        const int page = static_cast<int>(input[i] >> 32);
        const auto location = static_cast<std::uint32_t>(input[i]);
        const int row = static_cast<int>(location & 7);
        if (page != previous) {
            auto* d = descriptors + 4 * count;
            d[0] = page;
            d[1] = count;
            d[2] = 0;
            d[3] = epoch;
            previous = page;
            ++count;
        }
        const int slot = count - 1;
        slots[location >> 3] = slot * width + row;
        descriptors[4 * slot + 2] |= 1 << row;
    }
    return count;
}
