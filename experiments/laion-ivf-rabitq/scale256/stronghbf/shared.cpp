// Shared read-only controller. Times are picoseconds, as in hbf_read_model.cpp.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using Tick = std::int64_t;
using StageCallback = Tick (*)(int slot, int batch_id, int row, int step);
constexpr Tick never = std::numeric_limits<Tick>::max();
constexpr int Banks = 32, Window = 64;
constexpr Tick Sense = 2720000, Core = 256000, Other = 305000;
// Grade-1 payload + 16 B response control at 48 GB/s per channel, rounded up.
constexpr Tick Link = (4112LL * 1000 + 47) / 48;
enum class Stage { pre, code, post, raw, rank, finished };
struct Inputs {
    const Tick *gpu;
    const int *pages[2];
    const Tick *offset[2];
};
struct Batch {
    int id = -1, row = -1, next = 0, stop = 0, unfinished = 0;
    Stage stage = Stage::finished;
};
struct Pending { int page, slot, kind; };
struct Flight {
    Tick end;
    int bank, slot, kind;
    bool operator<(const Flight& other) const { return end > other.end; }
};
struct Measures {
    double gpu, media, dual, gpu_media, qd_area, code_active, raw_active;
    Tick reads, code_reads, raw_reads, senses, max_qd;
};

class Replay {
    const Inputs in;
    const int groups, slots, depth, mode;
    const bool bounded_link;
    const Tick *arrival;
    const int *row;
    Tick *finished;
    const Tick trim_start;
    const StageCallback callback;
    std::vector<Batch> jobs;
    std::vector<Flight> events;
    std::array<Pending,Window> window;
    std::array<int,Banks> resident{}, busy{};
    std::array<Tick,Banks> bank_free{};
    std::array<Tick,2> core_free{}, link_free{};
    std::array<int,2> inflight{};
    int available = 0, rr = 0, gpu_slot = -1, admitted = 0, completed = 0;
    Tick now = 0, gpu_end = never, pair_deadline = never;
    Measures measure{};

    void finished_pages(Batch& batch, int kind) {
        batch.stage = kind == 0 ? Stage::post : Stage::rank;
    }
    void begin_pages(Batch& batch, int kind) {
        batch.stage = kind == 0 ? Stage::code : Stage::raw;
        batch.next = int(in.offset[kind][batch.row]);
        batch.stop = int(in.offset[kind][batch.row + 1]);
        batch.unfinished = batch.stop - batch.next;
        if (mode == 2 || !batch.unfinished) finished_pages(batch, kind);
    }
    void release() {
        if (gpu_end == now) {
            auto& b = jobs[gpu_slot];
            if (b.stage == Stage::pre) begin_pages(b,0);
            else if (b.stage == Stage::post) begin_pages(b,1);
            else {
                b.stage = Stage::finished;
                finished[b.id] = now;
                ++completed;
            }
            gpu_slot = -1;
            gpu_end = never;
        }
        while (!events.empty() && events.front().end == now) {
            auto e = events.front();
            std::pop_heap(events.begin(),events.end());
            events.pop_back();
            --busy[e.bank];
            --inflight[e.kind];
            if (now > trim_start) {
                ++measure.reads;
                if (e.kind == 0) ++measure.code_reads;
                else ++measure.raw_reads;
            }
            auto& b = jobs[e.slot];
            if (--b.unfinished == 0) finished_pages(b,e.kind);
        }
    }
    bool admit_and_launch() {
        for (auto& b : jobs) {
            if (b.stage == Stage::finished && admitted < groups && arrival[admitted] <= now) {
                b.id = admitted;
                b.row = row[admitted++];
                b.stage = Stage::pre;
            }
        }
        if (gpu_slot >= 0) return true;
        // Oldest ready batch first. Waiting for media does not hold the GPU.
        int chosen = -1;
        for (int j=0;j<slots;++j) {
            auto& b = jobs[j];
            if (b.stage != Stage::pre && b.stage != Stage::post && b.stage != Stage::rank) continue;
            if (chosen < 0 || b.id < jobs[chosen].id) chosen = j;
        }
        if (chosen < 0) return true;
        auto& b = jobs[chosen];
        int step = b.stage == Stage::pre ? 0 : (b.stage == Stage::post ? 1 : 2);
        const Tick duration = callback ? callback(chosen,b.id,b.row,step) : in.gpu[b.row*3 + step];
        if (duration <= 0 || duration >= never-now) return false;
        gpu_slot = chosen;
        gpu_end = now + duration;
        return true;
    }
    void fill() {
        // One global lookahead and round-robin admission of producers with ready addresses.
        while (available < Window) {
            int s = -1;
            for (int k=0; k<slots; ++k) {
                int candidate = (rr + k) % slots;
                const auto& b = jobs[candidate];
                if ((b.stage == Stage::code || b.stage == Stage::raw) && b.next < b.stop) {
                    s = candidate;
                    break;
                }
            }
            if (s < 0) break;
            rr = (s + 1) % slots;
            auto& b = jobs[s];
            int kind = b.stage == Stage::code ? 0 : 1;
            window[available++] = {in.pages[kind][b.next++], s, kind};
        }
    }
    void issue() {
        if (mode == 2) return;
        fill();
        if (mode == 3 && events.empty() && available && gpu_slot >= 0) {
            unsigned ready = 0;
            for (const auto& b : jobs) {
                if (b.stage == Stage::code) ready |= 1;
                if (b.stage == Stage::raw) ready |= 2;
            }
            const auto producer = jobs[gpu_slot].stage;
            if ((ready == 1 && producer == Stage::post) || (ready == 2 && producer == Stage::pre)) {
                // An opposite-category producer has actually started. Its addresses
                // remain hidden until completion. If it runs long, release after 2 ms.
                if (pair_deadline == never) pair_deadline = now + 2000000000;
                if (now < pair_deadline) return;
            }
        }
        pair_deadline = never;
        while (available && int(events.size()) < depth) {
            int chosen = -1;
            for (int i=0; i<available; ++i) {
                const auto p = window[i];
                if (mode == 1 && inflight[1-p.kind]) continue;
                if (chosen < 0) chosen = i;
                if (!busy[p.page % Banks]) { chosen=i; break; }
            }
            if (chosen < 0) return;
            const auto p = window[chosen];
            --available;
            std::memmove(window.data()+chosen,window.data()+chosen+1,(available-chosen)*sizeof(Pending));
            const int bank = p.page % Banks, channel = bank % 2;
            const bool hit = resident[bank] == p.page;
            resident[bank] = p.page;
            if (!hit && now >= trim_start) ++measure.senses;
            bank_free[bank] = std::max(now,bank_free[bank]) + (hit ? 0 : Sense);
            Tick end;
            if (bounded_link) {
                core_free[channel] = std::max(bank_free[bank],core_free[channel]) + Core;
                link_free[channel] = std::max(core_free[channel],link_free[channel]) + Link;
                end = link_free[channel] + Other - Link;
            } else {
                // The legacy controller preserves FIFO channel delivery even
                // with its per_channel duration fixed at zero.
                core_free[channel] = std::max(bank_free[bank],core_free[channel]);
                end = core_free[channel] + Core + Other;
            }
            ++busy[bank];
            ++inflight[p.kind];
            events.push_back({end,bank,p.slot,p.kind});
            std::push_heap(events.begin(), events.end());
            measure.max_qd = std::max(measure.max_qd, Tick(events.size()));
            fill();
        }
    }
public:
    Replay(Inputs input, int n, int workers, int qd, int policy, bool link,
           const Tick* ready, const int* rows, Tick* done, Tick trim, StageCallback live)
        : in(input),groups(n),slots(workers),depth(qd),mode(policy),bounded_link(link),
          arrival(ready),row(rows),finished(done),trim_start(trim),callback(live),jobs(slots) {
        resident.fill(-1);
        events.reserve(depth);
    }
    int run(Measures *result) {
        while (completed < groups) {
            release();
            if (!admit_and_launch()) return 3;
            issue();
            if (completed == groups) break;
            Tick next = std::min(gpu_end, pair_deadline);
            if (!events.empty()) next = std::min(next,events.front().end);
            if (admitted < groups && std::any_of(jobs.begin(), jobs.end(),
                    [](const Batch& b) { return b.stage == Stage::finished; }))
                next = std::min(next,arrival[admitted]);
            if (next == never || next <= now) return 1;
            const double interval = double(std::max<Tick>(0,next-std::max(now,trim_start)));
            if (gpu_slot >= 0) measure.gpu += interval;
            if (!events.empty()) measure.media += interval;
            if (!events.empty() && gpu_slot >= 0) measure.gpu_media += interval;
            if (inflight[0] && inflight[1]) measure.dual += interval;
            if (inflight[0]) measure.code_active += interval;
            if (inflight[1]) measure.raw_active += interval;
            measure.qd_area += events.size()*interval;
            now = next;
        }
        *result = measure;
        return 0;
    }
};
// Policies: 0 natural, 1 separate categories, 2 zero media, 3 bounded wait to pair.
static int execute(const Tick *gpu, const int *code, const Tick *coff,
    const int *raw, const Tick *roff, int groups, int workers, int qd, int policy,
    int bounded, const Tick *ready, const int *rows, Tick *done, Tick trim, Measures *result,
    StageCallback live) {
    if (groups < 1 || workers < 1 || workers > 4 || qd < 1 || qd > 256 || policy < 0 || policy > 3) return 2;
    Inputs in{gpu,{code,raw},{coff,roff}};
    return Replay(in,groups,workers,qd,policy,bounded,ready,rows,done,trim,live).run(result);
}
extern "C" int simulate(const Tick *gpu, const int *code, const Tick *coff,
    const int *raw, const Tick *roff, int groups, int workers, int qd, int policy,
    int bounded, const Tick *ready, const int *rows, Tick *done, Tick trim, Measures *result) {
    return execute(gpu,code,coff,raw,roff,groups,workers,qd,policy,bounded,ready,rows,done,trim,result,nullptr);
}
extern "C" int simulate_live(const Tick *gpu, const int *code, const Tick *coff,
    const int *raw, const Tick *roff, int groups, int workers, int qd, int policy,
    int bounded, const Tick *ready, const int *rows, Tick *done, Tick trim, Measures *result,
    StageCallback callback) {
    if (!callback) return 2;
    return execute(gpu,code,coff,raw,roff,groups,workers,qd,policy,bounded,ready,rows,done,trim,result,callback);
}
