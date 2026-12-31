#pragma once
// E032 read-only Base Die layout. Inputs are the two address/length words of
// a GPU request. The host stripes whole 4 KiB vector pages over 16 channels.
#ifdef __CUDACC__
#define HBF32_FN __host__ __device__ constexpr
#else
#define HBF32_FN constexpr
#endif
namespace hbf32 {
constexpr unsigned channels = 16, dies_per_channel = 4, banks_per_die = 16;
constexpr unsigned pages_per_block = 256; // product parameter, OCP §5.4.1
struct Address {
    unsigned channel, die, bank, block, page_in_block, first_lane, width;
};
HBF32_FN bool valid(unsigned local64, unsigned channel_width) {
    unsigned first = (local64 & 63u) / 16u;
    unsigned width = channel_width >> 4;
    return (local64 & 15u) == 0 && width >= 1 && width <= 4 - first;
}
HBF32_FN Address decode(unsigned local64, unsigned channel_width) {
    unsigned dlu = local64 / 64;
    unsigned row = dlu / (banks_per_die * dies_per_channel);
    return {channel_width & 15u, (dlu / banks_per_die) % dies_per_channel,
            dlu % banks_per_die, row / pages_per_block, row % pages_per_block,
            (local64 & 63u) / 16u, channel_width >> 4};
}
HBF32_FN unsigned global_page(Address address) {
    unsigned row = address.block * pages_per_block + address.page_in_block;
    unsigned dlu = (row * dies_per_channel + address.die) * banks_per_die + address.bank;
    return dlu * channels + address.channel;
}
HBF32_FN unsigned bank_id(Address address) {
    return (address.die * banks_per_die + address.bank) * channels + address.channel;
}
}
#undef HBF32_FN
