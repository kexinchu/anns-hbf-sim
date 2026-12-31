// Open-arrival extension to the LAION reduced HBF page-service model. Times in ns.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <queue>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using Time = int64_t;
namespace fs = std::filesystem;
constexpr int batch = 32, corpus_queries = 4096, groups = corpus_queries / batch;
constexpr int max_top = 256, blocks = 2048, max_inflight = 1024;
constexpr Time sense = 2720, transfer = 561, timeout = 250000;

struct Page {
    int id, block, bank;
    uint32_t queries;
};
struct Service {
    std::array<int, batch> ready{};
    int tail = 0;
    Time foreground_floor = 0;
};
struct Die {
    std::array<Time, 4> lanes{}; // Four credits on each of the two dies.
    std::array<Time, 16> banks{};
    Time write_end = 0;
    Time sense_ns = sense, transfer_ns = transfer;
    Time read(int bank) {
        auto slot = std::min_element(lanes.begin(), lanes.end());
        assert(*slot >= write_end);
        banks[bank] = std::max(banks[bank], *slot) + sense_ns;
        return *slot = banks[bank] + transfer_ns;
    }
    Time drain() const { return *std::max_element(lanes.begin(), lanes.end()); }
    void rewrite(Time duration) {
        write_end = drain() + duration;
        lanes.fill(write_end);
        banks.fill(write_end);
    }
};
struct State {
    std::array<int, blocks> counts{};
    int threshold;
    Time duration;
    int prefetch_policy; // 0 immediate drain, 1 candidate-aware, 2 FIFO pre-read
    int refreshes = 0, staged = 0;
    int64_t senses = 0;
    bool demand = false;
    bool fallback_at_limit = false;
};

static void read_page(Die& die, const Page& page, Service& g) {
    const Time completion = die.read(page.bank);
    assert(completion < INT32_MAX);
    for (uint32_t mask = page.queries; mask; mask &= mask - 1) {
        int i = std::countr_zero(mask);
        g.ready[i] = std::max(g.ready[i], static_cast<int>(completion));
    }
}

static Service schedule(const std::vector<Page>& pages, State* state, double foreground_scale = 1) {
    Service result;
    Die die;
    die.sense_ns = std::llround(sense * foreground_scale);
    die.transfer_ns = std::llround(transfer * foreground_scale);
    std::vector<bool> served(pages.size());
    for (size_t p = 0; p < pages.size(); ++p) {
        if (served[p]) continue;
        const int hot = pages[p].block;
        // With deferred refresh the Xth sense is legal, but no (X+1)th
        // sense may issue until the complete rewrite finishes.
        bool before_read = state && state->demand && state->counts[hot] == state->threshold;
        if (!before_read) {
            read_page(die, pages[p], result);
            if (!state) continue;
            assert(state->counts[hot] < state->threshold);
            if (++state->counts[hot] < state->threshold) continue;
            if (state->demand) {
                if (!state->fallback_at_limit) continue;
                const bool reuse_known = std::any_of(pages.begin()+p+1, pages.end(),
                    [&](const Page& next) { return next.block == hot; });
                if (reuse_known) continue;
            }
        }
        // Stop reading the due block immediately. Finish queries using other
        // blocks only, with both a page cap and a bounded drain-to-start delay.
        if (state->prefetch_policy == 2) {
            const Time limit = die.drain() + 40000;
            int left = 32;
            for (size_t j=p+1; left && j<pages.size(); ++j) {
                const auto& next=pages[j];
                if (served[j] || state->counts[next.block]>=state->threshold-1) continue;
                auto trial=die;
                trial.read(next.bank);
                if (trial.drain()>limit) break;
                read_page(die, next, result);
                ++state->counts[next.block];
                served[j]=true;
                --left;
                ++state->staged;
            }
        }
        if (state->prefetch_policy == 1) {
            auto limit = die.drain() + 40000;
            int left = 32;
            uint32_t tried = 0;
            while (left) {
                std::array<int, batch> missing{};
                uint32_t forbidden = tried;
                for (size_t j = p + 1; j < pages.size(); ++j) {
                    if (served[j]) continue;
                    const Page& next = pages[j];
                    if (state->counts[next.block] >= state->threshold - 1)
                        forbidden |= next.queries;
                    for (auto m = next.queries; m; m &= m - 1) ++missing[std::countr_zero(m)];
                }
                int best = -1;
                for (int q = 0; q < batch; ++q) {
                    if ((forbidden >> q) & 1u || !missing[q] || missing[q] > left) continue;
                    if (best < 0 || missing[q] < missing[best]) best = q;
                }
                if (best < 0) break;
                tried |= uint32_t{1} << best;
                auto trial = die;
                std::vector<size_t> chosen;
                std::array<int, max_top> candidate_blocks;
                bool safe = true;
                for (size_t j = p + 1; j < pages.size(); ++j) {
                    if (served[j] || !((pages[j].queries >> best) & 1u)) continue;
                    const auto& next = pages[j];
                    auto end = candidate_blocks.begin() + chosen.size();
                    int extra = 1 + std::count(candidate_blocks.begin(), end, next.block);
                    if (state->counts[next.block] + extra >= state->threshold) safe = false;
                    *end = next.block;
                    trial.read(next.bank);
                    chosen.push_back(j);
                }
                if (!safe || trial.drain() > limit) continue;
                for (auto j : chosen) {
                    read_page(die, pages[j], result);
                    ++state->counts[pages[j].block];
                    served[j] = true;
                    --left;
                    ++state->staged;
                }
            }
        }
        die.rewrite(state->duration);
        state->counts[hot] = 0;
        ++state->refreshes;
        if (before_read) {
            read_page(die, pages[p], result);
            ++state->counts[hot];
        }
    }
    result.tail = die.drain();
    return result;
}

struct Group {
    std::vector<Page> pages;
    Service normal;
    double foreground_scale = 1;
    Time foreground_floor = 0;
};
using Pair = std::array<Group, 2>;
using Response = std::array<Service, 2>;
static std::vector<Pair> load_groups(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    const auto bytes = fs::file_size(file);
    const auto top = bytes / (corpus_queries * sizeof(int));
    if ((top != 16 && top != max_top) || bytes != top * corpus_queries * sizeof(int))
        throw std::runtime_error("expected fixed Top-16 or Top-256 trace");
    std::vector<int> ids(corpus_queries * top);
    f.read(reinterpret_cast<char*>(ids.data()), bytes);
    if (!f || f.peek()!=EOF) throw std::runtime_error("invalid page trace");
    std::vector<Pair> trace(groups);
    for (int i = 0; i < groups; ++i) {
        std::unordered_map<int, int> lookup;
        for (int q = 0; q < batch; ++q) for (size_t k=0; k<top; ++k) {
            const int pg = ids[(i*batch+q)*top+k];
            assert(pg >= 0 && pg < 524288);
            auto& pages = trace[i][pg % 2].pages;
            auto [it, fresh] = lookup.emplace(pg, pages.size());
            if (fresh) pages.push_back({pg, pg / (32 * 256) * 32 + pg % 32, pg / 2 % 16, 0});
            pages[it->second].queries |= uint32_t{1} << q;
        }
        for (auto& g : trace[i]) g.normal = schedule(g.pages, nullptr);
    }
    // Optional timing sensitivity: match each no-refresh group to a separate
    // shared-QD reference. Maintenance wall time and counter semantics are unchanged.
    const auto reference = file.string() + ".target-ns";
    if (fs::exists(reference)) {
        std::ifstream in(reference);
        for (auto& pair : trace) {
            double target;
            if (!(in >> target) || !std::isfinite(target) || target <= 0)
                throw std::runtime_error("invalid foreground reference");
            const auto longest = std::max(pair[0].normal.tail, pair[1].normal.tail);
            for (auto& group : pair) {
                group.foreground_floor = std::llround(target);
                group.foreground_scale = target / longest;
                group.normal = schedule(group.pages, nullptr, group.foreground_scale);
            }
        }
        double extra;
        if (in >> extra) throw std::runtime_error("unexpected extra foreground reference");
    }
    return trace;
}

// For rare groups with already-due blocks, cache the service timeline after
// prepaying the first k required rewrites. Admission later decides which k
// can start in one contiguous, unoccupied interval on this same die.
using Hints = std::unordered_map<int, std::vector<Service>>;
static std::vector<Response> medium(const std::vector<Pair>& trace, int n, State& s,
                                    Hints* hints = nullptr) {
    std::vector<Response> service(n);
    for (int i=0; i<n; ++i) for (int d=0; d<2; ++d) {
        const auto& g = trace[i % groups][d];
        s.senses += g.pages.size();
        size_t advanced=0;
        bool due=false;
        if (s.threshold) for (auto& p : g.pages) {
            ++advanced;
            if (++s.counts[p.block] >= s.threshold) { due=true; break; }
        }
        if (due) {
            for (size_t k=0; k<advanced; ++k) --s.counts[g.pages[k].block];
            if (hints && s.demand && !s.fallback_at_limit) {
                State prepaid = s;
                for (const auto& page : g.pages) {
                    if (prepaid.counts[page.block] != s.threshold) continue;
                    prepaid.counts[page.block] = 0;
                    State temp = prepaid;
                    (*hints)[2*i+d].push_back(schedule(g.pages, &temp, g.foreground_scale));
                }
            }
            service[i][d]=schedule(g.pages, &s, g.foreground_scale);
        } else service[i][d]=g.normal;
        service[i][d].foreground_floor = g.foreground_floor;
    }
    return service;
}

#include "demand_forecast.hpp"

using Timing = std::array<std::vector<Time>, 7>;
static Timing read_gpu(const fs::path& dir) {
    Timing samples;
    for (int k=0; k<7; ++k) {
        std::string name = k==6 ? "search" : "rerank" + std::to_string(1<<k);
        std::ifstream in(dir / (name + ".ns"));
        Time v;
        while (in >> v) samples[k].push_back(v);
        if (samples[k].size()!=groups) throw std::runtime_error("invalid GPU sample trace");
    }
    return samples;
}
static void replay(const std::vector<Response>& service, const std::vector<double>& unit_arrivals,
                   const Timing& gpu, int rate, int seed, const State& state, std::ofstream& bins,
                   const Hints* hints=nullptr, int lookahead=0,
                   bool metrics=false, const Occurrences* index=nullptr,
                   const std::vector<Pair>* trace=nullptr) {
    const int n = service.size(), total = n*batch;
    const int warm = (n/50)*batch;
    std::array<uint32_t, 14000> hist{};
    auto forecast = index ? std::make_unique<Forecast>(*index,state,n) : nullptr;
    int pass = 0;
    int eligible = 0, early = 0, full_hidden = 0;
    Time hidden = 0;
    auto arrival = [&](int id) { return Time(unit_arrivals[id]*(1.e9/rate)); };
    Time now=0, first=0;
    int next=0, done=0, ranks=0;
    std::array<Time,2> die_free{};
    Time foreground_free = 0;
    using Item = std::pair<Time,int>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> waiting;
    std::deque<Item> ready;
    while (done < total) {
        while (!waiting.empty() && waiting.top().first<=now) {
            ready.push_back(waiting.top());
            waiting.pop();
        }
        if (ready.size()>=batch || (!ready.empty() && (now-ready.front().first>=timeout || next==n))) {
            int count=std::min<int>(batch,ready.size());
            int bucket=std::bit_width(unsigned(count-1));
            now += gpu[bucket][(ranks++ + seed) % groups];
            for (int j=0; j<count; ++j) {
                auto [t,id]=ready.front();
                ready.pop_front();
                assert(now>=t && t>=arrival(id));
                if (id>=warm) {
                    double ms = (now-arrival(id))/1e6;
                    int bin = ms<100 ? int(ms*100) : 10000+int(200*std::log(ms/100));
                    ++hist.at(bin);
                    pass += ms<=10;
                }
            }
            done+=count;
        } else if (next<n && (next+1)*batch-done<=max_inflight &&
                   arrival((next+1)*batch-1)<=now) {
            const Time search_start = now;
            now += gpu[6][next % groups];
            // In the shared-QD sensitivity, a group consumes the measured
            // aggregate page service budget even when its two dies overlap
            // work across group boundaries.
            const auto dispatch = std::max(now, foreground_free);
            foreground_free = dispatch + service[next][0].foreground_floor;
            std::array<Time,2> start;
            Response dynamic;
            std::array<const Service*,2> chosen{};
            for (int d=0; d<2; ++d) {
                start[d]=std::max(die_free[d],dispatch);
                chosen[d]=&service[next][d];
                if (hints) {
                    const auto found=hints->find(2*next+d);
                    if (found!=hints->end()) {
                        const Time notice=lookahead==2 ? 0 : (lookahead==1 ? search_start : now);
                        const Time earliest=std::max(notice,die_free[d]);
                        const Time slack=start[d]-earliest;
                        const auto& choices=found->second;
                        eligible+=choices.size();
                        const int prepay=std::min<Time>(choices.size(),
                            (slack+state.duration-1)/state.duration);
                        if (prepay) {
                            const Time cost=prepay*state.duration;
                            hidden+=std::min(cost,slack);
                            full_hidden+=std::min<Time>(prepay,slack/state.duration);
                            early+=prepay;
                            start[d]=std::max(start[d],earliest+cost);
                            chosen[d]=&choices[prepay-1];
                        }
                    }
                }
                if (forecast) {
                    const Time notice=lookahead==2 ? 0 : (lookahead==1 ? search_start : now);
                    dynamic[d]=forecast->serve(next,d,(*trace)[next%groups][d],state,
                                                notice,die_free[d],start[d]);
                    chosen[d]=&dynamic[d];
                }
                die_free[d]=start[d]+chosen[d]->tail;
            }
            for (int q=0; q<batch; ++q) {
                Time t=now;
                for (int d=0; d<2; ++d)
                    if (auto r=chosen[d]->ready[q]) t=std::max(t,start[d]+r);
                waiting.emplace(t,next*batch+q);
            }
            ++next;
        } else {
            Time wake=INT64_MAX;
            if (!waiting.empty()) wake=waiting.top().first;
            if (!ready.empty()) wake=std::min(wake,ready.front().first+timeout);
            if (next<n && (next+1)*batch-done<=max_inflight)
                wake=std::min(wake,arrival((next+1)*batch-1));
            assert(wake>now && wake!=INT64_MAX);
            now=wake;
        }
        if (done>=warm && !first) first=now;
    }
    bins.write(reinterpret_cast<const char*>(hist.data()), sizeof(hist));
    auto quant = [&](double x) {
        int64_t need = std::ceil(x*(total-warm));
        for (int i=0; i<int(hist.size()); ++i) {
            need -= hist[i];
            if (need<=0) return i<10000 ? (i+1)/100. : 100*std::exp((i-9999)/200.);
        }
        throw std::runtime_error("incomplete histogram");
    };
    int rewrites=state.refreshes, staged=state.staged;
    int pending=std::count(state.counts.begin(),state.counts.end(),state.threshold);
    if (forecast) {
        rewrites=forecast->rewrites; staged=forecast->staged;
        eligible=forecast->known; early=forecast->early;
        full_hidden=forecast->full; hidden=forecast->hidden_ns;
        pending=forecast->verify(n,state);
    }
    std::cout<<rate<<','<<seed<<','<<total<<','<<rewrites<<','<<staged<<','
             <<state.senses<<','<<quant(.50)<<','<<quant(.99)<<','<<quant(.999)<<','
             <<double(pass)/(total-warm)<<','<<(total-warm)*1.e9/(now-first);
    if (metrics) std::cout<<','<<eligible<<','<<early<<','<<full_hidden<<','<<hidden/1e6<<','
        <<pending<<','<<(forecast ? forecast->fallback : 0)<<','<<(forecast ? forecast->wasted : 0);
    std::cout<<'\n';
}
static void check(bool passed) {
    if (!passed) throw std::runtime_error("refresh boundary test failed");
}
static void contract() {
    const Time write=1000000;
    // Two reads in the same block, a newly due block, then another independent block.
    std::vector<Page> pages{{0,0,0,1},{32,0,0,2},{2,2,1,4},{64,0,0,8}};
    auto normal=schedule(pages,nullptr);
    State s{};
    s.threshold=2;
    s.duration=write;
    auto r=schedule(pages,&s);
    check(s.refreshes==1 && s.counts[0]==1 && s.counts[2]==1);
    check(r.ready[1]<write && r.ready[2]>write && r.ready[3]>write);
    s=State{};
    s.threshold=2;
    s.duration=write;
    s.prefetch_policy=1;
    auto a=schedule(pages,&s);
    check(s.staged==1 && s.refreshes==1 && a.ready[2]<write && a.ready[3]>write);
    check(a.ready[2]<=normal.ready[2] && a.ready[3]>=r.ready[3]);
    // Independent die has its own lanes, remains readable during die 0 rewrite.
    auto other=schedule({{1,1,0,1},{3,3,1,1}},nullptr);
    check(other.ready[0]<write && other.tail<r.ready[3]);

    // A cold block with no subsequent consumer may stay due under pure demand;
    // strict fallback rewrites it as soon as the last legal sense completes.
    State lazy{};
    lazy.threshold=4;
    lazy.duration=write;
    lazy.counts[0]=3;
    lazy.demand=true;
    auto strict=lazy;
    strict.fallback_at_limit=true;
    const std::vector<Page> last{{0,0,0,1}};
    schedule(last,&lazy);
    schedule(last,&strict);
    check(lazy.refreshes==0 && lazy.counts[0]==4 && strict.refreshes==1);
    auto resumed=schedule(last,&lazy);
    check(resumed.ready[0]>write && lazy.refreshes==1 && lazy.counts[0]==1);

    // Three announced pages with just two reads left prove the rewrite is needed.
    // Exercise zero, partial, and complete overlap, plus independent block aging.
    std::vector<Pair> tiny(groups);
    auto& g=tiny[0][0];
    g.pages={{0,0,0,1},{32,0,0,1},{64,0,0,1}};
    g.normal=schedule(g.pages,nullptr);
    auto occurrences=std::make_unique<Occurrences>(tiny);
    State aged{};
    aged.threshold=4;
    aged.counts[0]=2;
    aged.duration=write;
    aged.demand=true;
    aged.fallback_at_limit=true;
    for (auto gap : {Time{0},write/2,2*write}) {
        Forecast forecast(*occurrences,aged,1);
        Time start=gap;
        auto group=forecast.serve(0,0,g,aged,0,0,start);
        check(forecast.known==1 && forecast.rewrites==1);
        check(forecast.hidden_ns==std::min(write,gap));
        check(forecast.wasted==(gap ? 2 : 0) && !forecast.verify(1,aged));
        check(group.ready[0]>0 && start>=gap && (gap==0 || start>=write));
    }

    // A query requiring 256 pages cannot retire after a useful prefix arrives.
    std::vector<Page> full;
    for (int i = 0; i < max_top; ++i)
        full.push_back({32 * i, 0, 0, 1});
    State end_of_block{};
    end_of_block.threshold = max_top - 1;
    end_of_block.duration = write;
    end_of_block.prefetch_policy = 1;
    auto wide = schedule(full, &end_of_block);
    check(end_of_block.refreshes == 1 && end_of_block.counts[0] == 1);
    check(wide.ready[0] == wide.tail && wide.tail >= schedule(full, nullptr).tail + write);
}
int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="--self-test") { contract(); return 0; }
    if (argc==3 && std::string(argv[1])=="--foreground") {
        for (const auto& g:load_groups(argv[2]))
            std::cout << std::max(g[0].normal.tail,g[1].normal.tail) << '\n';
        return 0;
    }
    if (argc!=10 && argc!=11) return 2;
    const std::string mode = argc==11 ? argv[10] : "eager";
    const bool predictive=mode=="predict" || mode=="predict-demand" ||
                          mode=="predict-search" || mode=="predict-oracle";
    if (!predictive && mode!="eager" && mode!="demand" && mode!="candidate" && mode!="search-oracle"
        && mode!="fallback" && mode!="gap-oracle") return 2;
    fs::path out=argv[1];
    auto trace=load_groups(out / (std::string(argv[2])+".bin"));
    State state{};
    state.threshold=std::stoi(argv[3]);
    state.duration=std::llround(1e6*std::stod(argv[4]));
    state.prefetch_policy=std::stoi(argv[5]);
    state.demand=mode!="eager";
    state.fallback_at_limit=mode=="fallback" || (predictive && mode!="predict-demand");
    if (state.demand && (state.threshold<2 || state.duration<=0)) return 2;
    int seed=std::stoi(argv[6]), n=std::stoi(argv[7]);
    assert(n>50 && state.threshold>=0 && state.duration>=0);
    std::mt19937 rng(seed);
    if (state.threshold && seed!=0) for (auto& c:state.counts)
        c=std::uniform_int_distribution<int>(0,state.threshold-1)(rng);
    auto initial=state.counts;
    Hints hints;
    const bool use_hints=mode=="candidate" || mode=="search-oracle" || mode=="gap-oracle";
    auto index=predictive ? std::make_unique<Occurrences>(trace) : nullptr;
    State clock_state=state;
    if (predictive) clock_state.threshold=0;
    auto service=medium(trace,n,clock_state,use_hints ? &hints : nullptr);
    if (!predictive) state=clock_state;
    else state.senses=clock_state.senses;
    if (state.threshold && !predictive) {
        int64_t diff=0;
        for (int b=0;b<blocks;++b) {
            assert(state.counts[b]<=state.threshold);
            diff+=state.counts[b]-initial[b];
        }
        assert(diff+int64_t(state.refreshes)*state.threshold==state.senses);
    }
    auto timing=read_gpu(out);
    std::mt19937 arrivals_rng(seed+2347);
    std::exponential_distribution<double> exp(1.);
    std::vector<double> arrivals(n*batch);
    double sum=0;
    for (auto& a:arrivals) a=sum+=exp(arrivals_rng);
    std::string rates=argv[8];
    std::replace(rates.begin(),rates.end(),',',' ');
    std::istringstream in(rates);
    int rate;
    std::ofstream bins(argv[9],std::ios::binary);
    if (!bins) return 3;
    while(in>>rate) replay(service,arrivals,timing,rate,seed,state,bins,
        use_hints ? &hints : nullptr,(mode=="gap-oracle" || mode=="predict-oracle") ? 2 :
        ((mode=="search-oracle" || mode=="predict-search") ? 1 : 0),argc==11,index.get(),&trace);
}
