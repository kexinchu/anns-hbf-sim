#include "address.hpp"
#include "../../E031_spann-segment-submit/code/clock.cpp"

struct CommandAddress {
    std::uint32_t local64, channel_width;
};
static_assert(sizeof(CommandAddress)==8);
struct BankStats {
    T earliest_sense, wait, queued, first_receive;
};
static_assert(sizeof(BankStats)==4*sizeof(T));

extern "C" int ocp_segmented(int nb, int grain, int cap, int window, const double* meta,
    const double* work, const CommandAddress* commands, const int* refs, const uint8_t* expected_widths,
    double* log, double* stats, const int* gate_offsets, const int* ends, const T* gate_delays,
    T* seen, T* score_rx, T* front_rx, BankStats* batches) {
    for(int k=0;k<nb;++k) batches[k]={INT64_MAX,0,0,-1};
    auto issue=[&](Controller& io,T at,int offset,int local,int tag){
        const auto command=commands[offset];
        assert(hbf32::valid(command.local64,command.channel_width));
        const auto address=hbf32::decode(command.local64,command.channel_width);
        assert(address.width==expected_widths[local]);
        // The legacy FIFO engine accepts an integer unit selector. All IDs
        // here are in [0,1024), so its modulo 20,000 leaves them unchanged.
        // Low selector bits route completions to the issuing UCIe channel.
        const auto unit=hbf32::bank_id(address);
        assert(unit<1024 && unit%hbf32::channels==address.channel);
        const T start=met.flat ? at : std::max(at,met.bank[unit]);
        auto& count=batches[tag>>bits];
        count.earliest_sense=std::min(count.earliest_sense,start);
        count.wait+=start-at;
        count.queued+=start>at;
        io.submit(at,unit,tag,address.width);
        return int(address.width);
    };
    auto first_receive=[&](int k,T at){ batches[k].first_receive=at; };
    return run_segmented(nb,grain,cap,window,meta,work,refs,log,stats,gate_offsets,ends,
                         gate_delays,seen,score_rx,front_rx,issue,first_receive);
}
