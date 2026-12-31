// The immutable trace index accelerates threshold bookkeeping. The host policy
// sees only the current candidate group, its block counters and the die queue.
struct Occurrences {
    std::array<std::array<int,blocks>,groups+1> prefix{};
    std::array<std::vector<int>,blocks> group_of_read;
    explicit Occurrences(const std::vector<Pair>& trace) {
        for (int i=0; i<groups; ++i) {
            prefix[i+1]=prefix[i];
            for (const auto& g : trace[i]) for (const auto& page : g.pages) {
                ++prefix[i+1][page.block];
                group_of_read[page.block].push_back(i);
            }
        }
    }
    int64_t before(int group, int b) const {
        return int64_t(group/groups)*prefix.back()[b]+prefix[group%groups][b];
    }
    int group_for(int b, int64_t read_number) const {
        const auto& cycle=group_of_read[b];
        const auto zero=read_number-1;
        return static_cast<int>(zero/cycle.size()*groups + cycle[zero%cycle.size()]);
    }
};

struct Forecast {
    const Occurrences& index;
    std::array<int64_t,blocks> reset_at{};
    std::vector<std::vector<int>> due;
    const int x;
    int rewrites=0, staged=0, known=0, early=0, full=0, fallback=0;
    int64_t wasted=0, hidden_ns=0;
    Forecast(const Occurrences& idx, const State& initial, int n)
        : index(idx), due(2*n), x(initial.threshold) {
        for (int b=0; b<blocks; ++b) {
            reset_at[b]=-initial.counts[b];
            if (!index.group_of_read[b].empty()) enqueue(b,reset_at[b]+x);
        }
    }
    void enqueue(int b,int64_t read_number) {
        const int key=2*index.group_for(b,read_number)+b%2;
        if (key<int(due.size())) due[key].push_back(b);
    }
    Service serve(int i,int d,const Group& g, const State& config,
                  Time notice, Time free, Time& start) {
        const auto& events=due[2*i+d];
        if (events.empty()) return g.normal;
        State local=config;
        for (int b=0;b<blocks;++b)
            if (b%2==d) local.counts[b]=static_cast<int>(index.before(i,b)-reset_at[b]);
        Time earliest=std::max(notice,free);
        for (int b : events) {
            const auto reads=index.before(i+1,b)-index.before(i,b);
            const int c=local.counts[b];
            assert(c>=0 && c<=x && c+reads>=x);
            if (c+reads==x) {
                if (config.fallback_at_limit) ++fallback;
                continue;
            }
            ++known;
            if (earliest>=start) continue;
            const Time credit=std::min(config.duration,start-earliest);
            hidden_ns+=credit;
            full+=credit==config.duration;
            ++early;
            ++rewrites;
            wasted+=x-c;
            local.counts[b]=0;
            earliest+=config.duration;
            start=std::max(start,earliest);
        }
        auto result=schedule(g.pages,&local,g.foreground_scale);
        rewrites+=local.refreshes;
        staged+=local.staged;
        for (int b : events) {
            const auto end=index.before(i+1,b);
            const int count=local.counts[b];
            reset_at[b]=end-count;
            const auto next=end+std::max(1,x-count);
            assert(index.group_for(b,next)>i);
            enqueue(b,next);
        }
        return result;
    }
    int verify(int n,const State& initial) const {
        int pending=0;
        int64_t delta=0,total=0;
        for (int b=0;b<blocks;++b) {
            auto senses=index.before(n,b);
            auto count=senses-reset_at[b];
            assert(count>=0 && count<=x);
            pending+=count==x;
            delta+=count-initial.counts[b];
            total+=senses;
        }
        assert(total+wasted==int64_t(rewrites)*x+delta);
        return pending;
    }
};
