#include "sg3_profile.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <cstdint>

static void must(bool ok) {
    if (!ok) throw std::logic_error("address audit");
}

int main() {
    using U = std::uint64_t;
    constexpr auto g = sg3::geometry;
    must(g.host_channels==16 && g.dies_per_channel==4 && g.banks_per_die==32);
    must(g.pages_per_block==256 && g.blocks_per_bank==256 && g.spare_blocks_per_bank==0);
    must(sg3::public_stripe==16 && sg3::pages==(1u<<27));
    U cases=0, neg=0;
    for(U block: {0,1,2,7,8,31,32,255,256,1023,1024,2047}) {
        for(U row: {0,1,2,3,4,5,6,7,8,15,16,31,32,63,64,127,128,247,248,249,250,251,252,253,254,255}) {
            for(U bank=0;bank<16;bank++) for(U ch=0;ch<16;ch++) {
                U page=(block<<16)|(row<<8)|(bank<<4)|ch;
                auto a=sg3::decode(ch,(page>>4)<<6);
                must(a.logical()==page && a.local==(page>>4));
                must(a.channel==ch && a.first==(block<<12)+bank && a.row==row);
                must(a.logical()==16*a.first+ch+256*row);
                must(a.bank==bank && a.die==(bank&3) && a.plane==(row&7));
                auto p=a.physical();
                must(p.channel==ch && p.die==(bank&3) && p.bank==((row&7)<<2)+(bank>>2));
                must(p.page==((page>>11)&255) && p.block==(page>>19) && !p.byte_offset);
                must(a.wire()==((page&~2047ull)|(bank&3)<<9|(row&7)<<6|(bank>>2)<<4|ch));
                ++cases;
            }
        }
    }
    for(auto ch:{0u,15u,16u,17u}) for(auto loc:{0u,1u,32u,63u,64u,536870848u,536870911u,536870912u,0xffffffffu}){
        bool valid=true;
        try { (void)sg3::decode(ch,loc); } catch (const std::invalid_argument&) {valid=false;}
        must(valid==(ch<16 && loc%64==0 && loc<536870912));
        neg+=!valid;
        ++cases;
    }
    for(U v:std::array<U,8>{0,1,2,3,4,UINT64_MAX-2,UINT64_MAX-1,UINT64_MAX})
        must(sg3::ps_ceil(v)==(U)(((unsigned __int128)v+2)/3));
    std::cout<<"checked_addresses="<<cases<<" invalid="<<neg<<" clock_boundaries=8\n";
}
