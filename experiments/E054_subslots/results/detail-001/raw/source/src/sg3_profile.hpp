#pragma once
#include "hbf_eventlab/runtime/simulation_runner.hpp"
#include <cstdint>
#include <stdexcept>

namespace sg3 {
using namespace hbf_eventlab;
using U = std::uint64_t;
inline constexpr unsigned channels=16, dies=4, banks=4, planes=8, rows=256;
inline constexpr unsigned public_stripe=dies*banks, lanes=public_stripe*planes;
inline constexpr unsigned ids=128, cores=2, rate=192, mocs=4096;
inline constexpr U pages=1ull<<27;
inline constexpr Geometry geometry{channels,dies,banks*planes,rows,256,0};
inline constexpr U ps_ceil(U ticks) {return ticks/3+(ticks%3!=0);}
inline constexpr U block_first_local(U local, U block_rows, U stripe) {
    return local/(block_rows*stripe)*(block_rows*stripe)+local%stripe;
}
// §5.7 block coordinates are host-visible. The physical cache key adds a
// plane. It must not change the host's R5 or the host block-first formula.
struct Address {
    U channel,local,first,row,bank,plane,die,lane,media_block,media_row;
    U logical(U width=channels) const {return local*width+channel;}
    U wire(U width=channels) const {
        return (((media_block*rows+media_row)*lanes)+die*(banks*planes)+lane)*width+channel;
    }
    PhysicalNandAddress physical() const {
        return {unsigned(channel),unsigned(die),unsigned(lane),media_block,unsigned(media_row),0};
    }
};
inline Address decode(U ch,U units,U width=channels) {
    if(ch>=width || units%64 || units>=pages/channels*64)
        throw std::invalid_argument("invalid SG3 channel or local address");
    U x=units/64, bank=x%public_stripe, plane=x/public_stripe%planes;
    return {ch,x,block_first_local(x,rows,public_stripe),x/public_stripe%rows,bank,
            plane,bank%dies,bank/dies+plane*banks,x/lanes/rows,x/lanes%rows};
}
inline void stages(ExecutionConfiguration& c) {
    c.ucie.overhead.request_fixed_latency=Tick{23000};
    c.ucie.overhead.response_fixed_latency=Tick{3000};
    c.core_propagation=Tick{2000};
    c.read_decode=Tick{100000};
}
inline ExecutionConfiguration read_config(U tr_us,bool strict) {
    ExecutionConfiguration c;
    c.static_read_image=c.enable_read_burst=true;
    c.ucie.speed_grade=UcieSpeedGrade::Grade3;
    c.ucie.accounting=LinkAccounting::PayloadV3;
    c.ucie.sg3_payload_rate=rate;
    c.media_timing.sense=Tick{tr_us*1000000};
    c.core_bytes_per_ns=128;
    stages(c);
    c.buffers.egress={8,32768};
    c.read_dispatch.wait=Tick{0};
    if(strict)c.arbitration_banks_per_die=banks;
    return c;
}
} // namespace sg3
