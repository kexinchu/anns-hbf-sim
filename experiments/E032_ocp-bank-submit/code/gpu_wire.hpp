// E032 device SQ. x is a 64-byte beat address relative to the chosen channel,
// y is the receive slot, z packs the channel and range length, w is the epoch.
#define OCP_HBF_SQ 1
__device__ __forceinline__ int4 encode_read(int page,int first,int width,int slot,int epoch) {
    int local64=(page/16)*64+first*16;
    return make_int4(local64,slot,(width<<4)|(page&15),epoch);
}

// The scoring fixture stores only referenced pages. Its sparse lookup is keyed
// by (channel,die,bank,block,page_in_block), independent of the host page number.
constexpr unsigned fixture_blocks=(7500000u+16*4*16*256-1)/(16*4*16*256);
__device__ __forceinline__ unsigned fixture_page(const hbf32::Address& a) {
    unsigned bank=(a.channel*4+a.die)*16+a.bank;
    return (bank*fixture_blocks+a.block)*256+a.page_in_block;
}
