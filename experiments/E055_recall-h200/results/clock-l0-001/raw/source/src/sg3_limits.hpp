#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string_view>

namespace sg3 {
struct Limits {
    using TickCount=std::uint64_t;
    unsigned parallel=8, issue_ps=1000, sink_ticks=4096, loss_permille=1000;
    bool enabled=false;
    static unsigned number(std::string_view s) {
        unsigned value{};
        auto [pos,ec]=std::from_chars(s.data(),s.data()+s.size(),value);
        if(ec!=std::errc{} || pos!=s.data()+s.size())throw std::invalid_argument("invalid limit");
        return value;
    }
    static Limits parse(char** args) {
        Limits x{number(args[0]),number(args[1]),number(args[2]),number(args[3]),true};
        if(!x.parallel || 8%x.parallel || !x.issue_ps || x.issue_ps>1000000 ||
           x.sink_ticks<4096 || x.sink_ticks>4096000 || !x.loss_permille || x.loss_permille>2000)
            throw std::invalid_argument("limit outside experiment domain");
        return x;
    }
    double cost(double base_loss) const {
        // Keep the original E039 score intensity, scaling the bandwidth theft
        // by the active receiver's bytes per tick. Applied only during overlap.
        double loss=base_loss*(4096./sink_ticks)*(loss_permille/1000.);
        if(!(loss>=0 && loss<1))throw std::invalid_argument("invalid overlap loss");
        return loss;
    }
};

// Exact sliding maxima in (t-window,t]. One tick is 1/3 ps.
class Bursts {
    using U=std::uint64_t;
    std::deque<U> times;
    std::size_t from=0;
public:
    std::size_t us=0,ten_us=0;
    void add(U t) {
        while(!times.empty() && t-times.front()>=30000000) {
            times.pop_front();
            if(from)--from;
        }
        while(from<times.size() && t-times[from]>=3000000)++from;
        times.push_back(t);
        us=std::max(us,times.size()-from);
        ten_us=std::max(ten_us,times.size());
    }
};
}
