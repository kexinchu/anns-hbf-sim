// Self-test. Compare disabled-cache mode with the unmodified E020 controller.
#include "bank.hpp"
#define Controller E020Controller
#include "../../E020_return-path/code/variable.hpp"
#undef Controller
#include <cstdio>
#include <cstdlib>

using Tick = std::int64_t;
constexpr Tick NEVER = std::numeric_limits<Tick>::max();
constexpr Tick SENSE = 60000000;
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); } } while (false)

static Tick ack(Controller& c, std::uint32_t expected) {
    for (;;) {
        Tick t = c.next_time();
        CHECK(t != NEVER);
        Tick tag = c.step();
        if (tag == -1) continue;
        CHECK(tag == expected);
        return t;
    }
}

static void boundary() {
    Controller c;
    Tick last = 0, busy = 0;
    CHECK(c.step() == -1);
    for (int count = 1; count <= 64; ++count) {
        for (int offset = 0; offset <= 64-count; ++offset) {
            const bool cold = last == 0;
            CHECK(c.submit(last, UINT32_MAX, 0, offset, count) == !cold);
            const Tick link = last + (cold ? SENSE : 0) + count*1000;
            if (cold) CHECK(c.next_time() == SENSE && c.step() == -1);
            CHECK(c.next_time() == link && c.step() == -1);
            CHECK(c.busy(link) == busy);
            CHECK(c.busy(link+count*32) == busy + count*32);
            last = ack(c, 0);
            CHECK(last == link + count*64);
            busy += count*64;
            CHECK(c.busy(last) == busy);
        }
    }
    CHECK(c.next_time() == NEVER);
    std::puts("PASS 2080 legal offset/length pairs, page UINT32_MAX, tag 0, partial busy time");
}

static void fifo() {
    for (int slots = 0; slots <= 2; ++slots) {
        Controller c(slots);
        Tick last = 0;
        auto request = [&](std::uint32_t page, bool expect_hit) {
            CHECK(c.submit(last, page, UINT32_MAX, 0, 1) == expect_hit);
            const Tick at = ack(c, UINT32_MAX);
            CHECK(at - last == (expect_hit ? 0 : SENSE) + 1064);
            last = at;
        };
        request(0, false);
        request(0, slots > 0);
        request(20000, false);
        request(16, false); // different bank, same channel
        if (slots == 2) request(0, true); // no promotion on hit
        request(40000, false);
        if (slots == 2) request(20000, true);
        request(0, false); // oldest evicted
        request(16, slots > 0);
    }
    std::puts("PASS disabled/single/double FIFO, independent banks, page 0, tag UINT32_MAX");
}

static void inflight() {
    Controller c;
    CHECK(!c.submit(0, 0, 1, 0, 1));
    CHECK(!c.submit(SENSE-1, 0, 2, 63, 1)); // no early fill or merge
    CHECK(c.next_time() == SENSE && c.step() == -1);
    CHECK(c.submit(SENSE, 0, 3, 63, 1)); // hit before the first ACK
    CHECK(ack(c, 1) == SENSE+1064);
    CHECK(ack(c, 3) == SENSE+2064);
    Tick t = ack(c, 2);
    CHECK(t == 2*SENSE+1064);
    CHECK(!c.submit(t, 20000, 4, 0, 1));
    t = ack(c, 4);
    CHECK(!c.submit(t, 40000, 5, 0, 1));
    // Sense on the bank proceeds while 1000 full-page hits drain through
    // one channel. The page is evicted before all these hits reach that link.
    for (int i = 0; i < 1000; ++i) CHECK(c.submit(t, 0, i+6, 0, 64));
    for (int i = 0; i < 1000; ++i) CHECK(ack(c, i+6) == t+(i+1)*64000+4096);
    CHECK(ack(c, 5) == t+64000000+4160);
    CHECK(!c.submit(t+64004160, 0, 1006, 0, 1));
    CHECK(ack(c, 1006) == t+64004160+SENSE+1064);
    CHECK(c.next_time() == NEVER);
    std::puts("PASS concurrent same-page misses, admission before ACK, staging under eviction");
}

static void ideal() {
    for (int slots = 0; slots <= 2; ++slots) {
        Controller c(slots);
        CHECK(!c.submit(0, 0, 1, 0, 1));
        Tick t = ack(c, 1);
        // Two forced hits on absent pages, both in bank 0. They still
        // serialize on channel 0 and the second ACK waits behind the first.
        CHECK(c.submit(t, 20000, 2, 32, 32, true));
        CHECK(c.submit(t, 40000, 3, 63, 1, true));
        CHECK(c.next_time() == t+32000);
        CHECK(ack(c, 2) == t+32000+2048);
        CHECK(ack(c, 3) == t+32000+2048+64);
        t += 32000+2048+64;
        CHECK(c.busy(t) == (1+32+1)*64);
        CHECK(c.submit(t, 0, 4, 0, 1, false) == (slots > 0));
        t = ack(c, 4);
        CHECK(!c.submit(t, 40000, 5, 0, 1));
        CHECK(ack(c, 5) == t+SENSE+1064);
    }
    std::puts("PASS force_hit skips sense even without slots, preserves cache, link, ACK, busy");
}

static void simultaneous() {
    Controller c;
    // All 16 lengths finish simultaneously, in order of transmission start.
    for (int i = 0; i < 16; ++i) CHECK(!c.submit(i*1000, i, 15-i, i, 64-i));
    Tick done = SENSE+64000;
    for (int i = 0; i < 16; ++i) {
        done += (64-i)*64;
        CHECK(ack(c, 15-i) == done);
    }
    CHECK(c.busy(done) == done-SENSE-64000);
    std::puts("PASS 16 simultaneous channel completions and shared sink serialization");
}

static void compare_e020(bool hot, int slots) {
    Controller c(slots);
    E020Controller ref;
    constexpr unsigned total = 65537;
    unsigned submitted = 0, completed = 0, events = 0;
    Tick busy = 0, now = 0;
    while (completed != total) {
        while (submitted < total && submitted-completed < 20000) {
            const unsigned tag = submitted++;
            const unsigned page = (tag*271u) % (hot ? 137u : total);
            const int lanes = 1+int(((tag*2654435761u) >> 24) & 3);
            const int start = (tag % (5-lanes));
            ref.submit(now, page, tag, lanes);
            CHECK(!c.submit(now, page, tag, start*16, lanes*16));
            busy += lanes*1024;
        }
        now = ref.next_time();
        CHECK(now != NEVER && c.next_time() == now);
        const Tick id = ref.step();
        CHECK(c.step() == id);
        ++events;
        if (id >= 0) ++completed;
        if (now < c.next_time() && now < ref.next_time()) CHECK(c.busy(now) == ref.busy(now));
    }
    CHECK(events == 3*total && c.next_time() == NEVER && ref.next_time() == NEVER);
    CHECK(c.busy(now) == busy && ref.busy(now) == busy);
    std::printf("PASS E020 comparison, %s, slots=%d, %u commands, %u identical event times/tags, busy=%lld ticks\n",
        hot ? "repeated pages" : "unique pages", slots, total, events, (long long)busy);
}

int main() {
    boundary();
    fifo();
    inflight();
    ideal();
    simultaneous();
    compare_e020(false, 0);
    compare_e020(false, 2);
    compare_e020(true, 0);
}
