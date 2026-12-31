// Small CPU-only differential tests. Link E016/media.cpp for end times, or
// compile with -DE019_CONTROLLER_TRACE and E017's two-line instrumentation
// of the same E016 file to compare every page and busy-time sample.
#include "controller.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

using I = std::int64_t;
using Page = std::int32_t;
using Pages = std::vector<Page>;
constexpr I scale = 3000000000LL;
#ifdef E019_CONTROLLER_TRACE
extern "C" double replay(int,const Page*,const double*,std::uint64_t*);
#else
extern "C" double replay(int,const Page*,const double*);
#endif

static int tests = 0, pages = 0, samples = 0;
static void test(const Pages& p, int style) {
    const int n = int(p.size());
    std::vector<I> ready(n);
    std::vector<double> ms(n);
    for (int i=0; i<n; ++i) {
        if (style==1) ready[i] = (i/5351)*19123789LL;
        if (style==2) ready[i] = (i/17331)*600680960LL + (i%17331)*17;
        if (style==3) ready[i] = I(i>0)*60068096LL;
        ms[i] = double(ready[i])/scale;
    }
#ifdef E019_CONTROLLER_TRACE
    std::vector<std::uint64_t> ref(n);
    double elapsed = replay(n,p.data(),ms.data(),ref.data());
#else
    double elapsed = replay(n,p.data(),ms.data());
#endif
    assert(std::isfinite(elapsed));
    Controller c;
    I t = 0;
    int issued = 0, done = 0, events = 0;
    std::vector<bool> seen(n);
    while (done < n) {
        while (c.next_time()==t) {
            const I tag = c.step();
            ++events;
            if (tag<0) continue;
            assert(tag<=UINT32_MAX);
            const auto i = ~static_cast<std::uint32_t>(tag);
            assert(i<std::uint32_t(issued) && !seen[i]);
            seen[i]=true;
#ifdef E019_CONTROLLER_TRACE
            assert(t==I(ref[done]));
#endif
            ++done;
        }
        while (issued<n && issued-done<20000 && ready[issued]<=t) {
            c.submit(t,p[issued],~static_cast<std::uint32_t>(issued));
            ++issued;
        }
        const I next = std::min(c.next_time(),
            (issued<n && issued-done<20000) ? ready[issued] : INT64_MAX);
        assert(next>t);
#ifdef E019_CONTROLLER_TRACE
        const auto busy = [&](I at) {
            const I partial = done==n ? 0 : std::max<I>(0,at-I(ref[done])+4096);
            assert(c.busy(at)==I(done)*4096+partial);
            ++samples;
        };
        busy(t);
        if (next!=INT64_MAX && next-t>1) busy(next-1);
#endif
        if (done<n) {assert(next<INT64_MAX);t=next;}
    }
    assert(c.next_time()==INT64_MAX && c.step()==-1);
    assert(t==std::llround(elapsed*scale) && c.busy(t)==I(n)*4096);
    assert(events==n*3 && issued==n);
    ++tests;
    pages += n;
}

static void tags() {
    Controller c;
    c.submit(0,0,90);
    c.submit(0,16,77);
    c.submit(0,1,UINT32_MAX);
    c.submit(0,20000,0);
    // Two simultaneous link completions use FIFO startup order. Page 16
    // waits for the same channel as page 0, and page 20000 for its bank.
    const I tags[] = {90,UINT32_MAX,77,0};
    const I times[] = {60068096,60072192,60132096,120068096};
    int done = 0;
    while(c.next_time()!=INT64_MAX) {
        I t=c.next_time(), tag=c.step();
        if (tag>=0) {
            assert(done<4 && tag==tags[done] && t==times[done]);
            ++done;
        }
    }
    assert(done==4 && c.busy(130000000)==4*4096);
}

int main(int argc, char** argv) {
    tags();
    test({},0);
    test({INT32_MAX},0);
    test({0,16,1,2,20000,40000,60000,16},0);
    test({2,0,16,1,5,0,20000,40000,60000,16},3);
    std::mt19937 rand(190047);
    for (int n : {19999,20000,20001,65539}) {
        Pages p(n);
        for (int j=0;j<n;++j) p[j]=j;
        test(p,0);
        for (int j=0;j<n;++j) p[j]=static_cast<Page>(rand()%7500000);
        test(p,1);
        test(p,2);
    }
    test(Pages(20001,17),0);
    if (argc>1) {
        std::ifstream f(argv[1],std::ios::binary);
        assert(f);
        Pages p(65537);
        f.read(reinterpret_cast<char*>(p.data()),p.size()*sizeof(Page));
        assert(f);
        test(p,0);
        test(p,1);
        test(p,2);
    }
    std::printf("PASS %d traces, %d page ACKs, %d busy samples, tag ordering\n",tests,pages,samples);
}
