// CPU unit tests for E020. Compile without -DNDEBUG. An optional argv[1]
// points to E016's raw pages.i32, of which only the first 65,539 are used.
#include "variable.hpp"
#define Controller E019Controller
#include "../../E019_continuous-feed/code/controller.hpp"
#undef Controller

#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <queue>
#include <random>
#include <tuple>
#include <vector>

using T = std::int64_t;
using U = std::uint32_t;
struct Page { T at; U page, tag; int lanes; };

// Independent time-ordered binary heap. One explicit resource each for all
// banks, all channels, and the receiver. Unlike Controller, do not schedule
// any future receiver write until the currently active one really finishes.
class Reference {
    static constexpr unsigned base = 20000, sink = base+16;
    struct Wait {
        std::vector<unsigned> pages;
        unsigned cursor = 0;
        bool idle() const { return pages.size()==cursor; }
    };
    using Completion = std::tuple<T,unsigned,T,unsigned>; // end, stage, start order, unit
    std::priority_queue<Completion,std::vector<Completion>,std::greater<Completion>> events;
    std::vector<Wait> devices = std::vector<Wait>(sink+1);
    const std::vector<Page>& desc;
    T serial=0, committed=0, active_since=0;

    void start(T at, unsigned u) {
        const auto& q=devices[u];
        const int n=desc[q.pages[q.cursor]].lanes;
        const unsigned kind = u<base ? 0 : (u<sink ? 1 : 2);
        const T dt = kind==0 ? 60000000 : (kind==1 ? 16000*n : 1024*n);
        if (u==sink) active_since=at;
        events.emplace(at+dt,kind,serial++,u);
    }
    void enqueue(T at, unsigned u, unsigned i) {
        auto& q=devices[u];
        const bool launch=q.idle();
        q.pages.push_back(i);
        if (launch) start(at,u);
    }
public:
    explicit Reference(const std::vector<Page>& p):desc(p) {}
    void submit(T at,unsigned i) { enqueue(at,desc[i].page%20000,i); }
    T next_time() const {return events.empty() ? INT64_MAX : std::get<0>(events.top());}
    T step() {
        const auto [now,kind,seq,u]=events.top();
        events.pop();
        auto& q=devices[u];
        const unsigned i=q.pages[q.cursor++];
        if (u==sink) {
            assert(now-active_since==desc[i].lanes*1024);
            committed+=now-active_since;
        }
        if (!q.idle()) start(now,u);
        if (kind==2) return desc[i].tag;
        enqueue(now,kind==0 ? base+(desc[i].page%16) : sink,i);
        return -1;
    }
    T busy(T now) const {return committed+(devices[sink].idle() ? 0 : now-active_since);}
};

static T runs=0, pages=0, full_pages=0, events=0, samples=0;
static void compare(const std::vector<Page>& input) {
    Controller actual;
    E019Controller original;
    Reference ref(input);
    const bool full=std::all_of(input.begin(),input.end(),[](auto x){return x.lanes==4;});
    const unsigned n=input.size();
    unsigned sent=0, ack=0;
    T wall=0, writes=0, count=0;
    for (;;) {
        while (ref.next_time()==wall) {
            assert(actual.next_time()==wall);
            const T tag=ref.step();
            assert(actual.step()==tag);
            if (full) {
                assert(original.next_time()==wall);
                assert(original.step()==tag);
            }
            ++count;
            if (tag>=0) ++ack;
        }
        while (sent<n && sent-ack < 20000 && input[sent].at<=wall) {
            const auto& p=input[sent];
            actual.submit(wall,p.page,p.tag,p.lanes);
            if (full) original.submit(wall,p.page,p.tag);
            ref.submit(wall,sent);
            writes+=1024*p.lanes;
            ++sent;
        }
        assert(actual.next_time()==ref.next_time());
        if (full) assert(original.next_time()==actual.next_time());
        const auto check=[&](T now) {
            assert(actual.busy(now)==ref.busy(now));
            if (full) assert(original.busy(now)==actual.busy(now));
            ++samples;
        };
        check(wall);
        const T next = std::min(ref.next_time(),
            sent<n && sent-ack<20000 ? input[sent].at : INT64_MAX);
        if (next==INT64_MAX) break;
        assert(next>wall);
        if (next>wall+1) check(next-1);
        wall=next;
    }
    assert(ack==n && sent==n && actual.busy(wall)==writes);
    assert(count==3*T(n) && actual.step()==-1);
    ++runs;
    events+=count;
    pages+=n;
    if (full) full_pages+=n;
}

static void analytic() {
    // Start order, not channel ID or tag, must arbitrate the four-way tie.
    // A short transfer starts after the first long one but overtakes it.
    const std::vector<Page> input={{0,15,UINT32_MAX,4},{8000,10,71,1},{16000,7,23,3},
                                   {32000,8,19,2},{48000,0,0,1}};
    compare(input);
    Controller c;
    for (auto p:input) c.submit(p.at,p.page,p.tag,p.lanes);
    const T order[]={71,UINT32_MAX,23,19,0};
    const T finish[]={60025024,60068096,60071168,60073216,60074240};
    int i=0;
    while (c.next_time()!=INT64_MAX) {
        T t=c.next_time(), tag=c.step();
        if (tag>=0) {
            assert(i<5 && tag==order[i] && t==finish[i]);
            ++i;
        }
    }
    assert(i==5 && c.busy(70000000)==11*1024);
}

int main(int argc, char** argv) {
    analytic();
    compare({});
    for (int lanes=1;lanes<=4;++lanes) compare({{1000,UINT32_MAX,0,lanes}});
    compare({{0,0,0,4},{0,16,2,1},{0,1,3,1},{0,20000,4,2},{0,40000,5,3}});
    compare({{0,4,10,4},{60068096,4,1,1},{60068096,4,9,3},{1000000000042LL,4,2,2}});
    std::mt19937 gen(200051);
    for (unsigned n : {19999u,20000u,20001u,65539u}) {
        std::vector<Page> p;
        for (unsigned i=0;i<n;++i) p.push_back({0,i,~i,4});
        compare(p);
        for (auto& row:p) row.lanes=int(gen()%4+1);
        compare(p);
        for (unsigned i=0;i<n;++i) {
            p[i].page=gen()%7500000;
            p[i].at=T(i/7111)*123569731+T(i%7111)*17;
        }
        compare(p);
        for (auto& row:p) row.lanes=4;
        compare(p);
    }
    std::vector<Page> p(20001);
    for (unsigned i=0;i<p.size();++i) p[i]={0,17,i,int(i%4+1)};
    compare(p);
    for (unsigned i=0;i<p.size();++i) p[i].page=i*16;
    compare(p);
    if (argc>1) {
        std::ifstream f(argv[1],std::ios::binary);
        p.resize(65539);
        for (unsigned i=0;i<p.size();++i) {
            f.read(reinterpret_cast<char*>(&p[i].page),sizeof(U));
            p[i].at=0; p[i].tag=~i; p[i].lanes=4;
        }
        assert(f);
        compare(p);
        for (auto& row:p) row.lanes=int(gen()%4+1);
        compare(p);
    }
    std::printf("PASS %lld cases, %lld pages (%lld full-page baseline), %lld events, %lld busy samples\n",
                (long long)runs,(long long)pages,(long long)full_pages,(long long)events,(long long)samples);
}
