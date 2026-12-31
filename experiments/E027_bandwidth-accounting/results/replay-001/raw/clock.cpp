// E020 buffered.cpp, extended to a configurable admission window.
// One controller per pass, one non-preemptive GPU. Ticks are 1/3000 ns.
// Group sizes and slot capacity are counts of physical 4 KiB pages.
// Each 10-double meta row points, via field 9, to a sequence of 6-double
// work rows. The caller provides sum(ceil(n/grain)) output rows of 26
// doubles in execution order. Per-batch groups are always scored in order.
// E020 HBF: one 4 KiB sense and one externally managed credit per page.
// The active 1..4 lanes share a single command. A lane is 1024 bytes.
// All times are ticks (3e9 per ms). Submit at nondecreasing current times,
// after processing events strictly before that time. Caller limits live pages
// to 20,000, releasing the credit only on a nonnegative step() result.
// Ties: sense, then channel, then receive ACK. Within a stage, FIFO by start.
// Fixed length reads, four monotonic transmission queues and a single serial
// sink. A shorter transmission on a different channel can overtake an older
// one. Never reorder the requests waiting at the same bank or channel.


#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>


struct Meter {
    using Tick = std::int64_t;
    bool flat;
    Tick bank[20000], channel[16], sums[8];
    std::uint16_t route[20001];
};
static thread_local Meter met{};
extern "C" void reset_meter(int flat) { met=Meter{};met.flat=flat; }
extern "C" void read_meter(std::int64_t* x){std::copy_n(met.sums,8,x);}
struct Controller {
private:
    using Time = std::int64_t;
    using Id = std::uint16_t;
    static constexpr Time never = std::numeric_limits<Time>::max();
    Time sense = 60000000;
    static constexpr Time lane_tx = 16000, lane_write = 1024;
    static constexpr unsigned banks = 20000, channels = 16, capacity = 20000;

    // id 0 is the null pointer for the intrusive queues, not a page tag.
    struct Node { std::uint32_t tag; Id next, lanes; };
    struct Queue { Id first, last; };
    struct Event { Time at; Id id; };
    template<unsigned Size>
    struct Events {
        static_assert((Size & (Size - 1)) == 0, "power-of-two event ring");
        Event ring[Size];
        unsigned head = 0, tail = 0;
        Time time() const noexcept { return head == tail ? never : ring[head].at; }
        void push(Time at, Id id) noexcept {
            ring[tail] = {at, id};
            tail = (tail+1) & (Size-1);
            assert(tail != head);
        }
        Event pop() noexcept {
            Event result = ring[head];
            head = (head+1) & (Size-1);
            return result;
        }
    };
    struct Transmissions {
        // At most 16 active links overall. A queue only contains completions
        // of transfers with the same length, hence FIFO by start and finish.
        Events<32> q[4];
        Time next = never;
        Time time() const noexcept { return next; }
        void start(Time at, Id channel, Id lanes) noexcept {
            const Time end = at + lanes*lane_tx;
            q[lanes-1].push(end, channel);
            next = std::min(next, end);
        }
        Id pop() noexcept {
            // Equal finish times: the longer transmission necessarily started
            // first. Identical lengths are already FIFO. No tag-based priority.
            const unsigned i = q[3].time()==next ? 3 : q[2].time()==next ? 2 :
                               q[1].time()==next ? 1 : 0;
            const Id channel = q[i].pop().id;
            next = std::min(std::min(q[0].time(), q[1].time()),
                            std::min(q[2].time(), q[3].time()));
            return channel;
        }
    };
    // Allocated once. Untouched event slots and page nodes need no clearing.
    struct State {
        Queue units[banks]{}, links[channels]{};
        Node nodes[capacity+1];
        Id free_head = 0, allocated = 0;
        Events<32768> reads, acks;
        Transmissions transmissions;
        Time sink = 0, scheduled = 0;

        Id acquire(std::uint32_t tag, Id lanes) noexcept {
            Id id = free_head;
            if (id) free_head = nodes[id].next;
            else {
                assert(allocated < capacity);
                id = ++allocated;
            }
            nodes[id] = {tag, 0, lanes};
            return id;
        }
        // Return true if this node starts service immediately.
        bool append(Queue& q, Id id) noexcept {
            const bool idle = q.first == 0;
            if (idle) q.first = id;
            else nodes[q.last].next = id;
            q.last = id;
            return idle;
        }
        Id take(Queue& q) noexcept {
            Id id = q.first;
            q.first = nodes[id].next;
            nodes[id].next = 0;
            return id;
        }
    };
    std::unique_ptr<State> s{new State};

public:
    explicit Controller(int readout_us=0) : sense(60000000+Time(readout_us)*3000000) { assert(readout_us>=0); }
    void submit(Time at, std::uint32_t page, std::uint32_t tag, int lanes) noexcept {
        assert(1 <= lanes && lanes <= 4);
        assert(at >= 0 && at <= next_time());
        const Id bank = static_cast<Id>(page % banks);
        met.sums[0]++;
        met.sums[1]+=sense;
        if(met.flat){
            Id id=s->acquire(tag,static_cast<Id>(lanes));
            met.route[id]=bank%channels;
            s->reads.push(at+sense,id);
            return;
        }
        Time stall=std::max(Time(0),met.bank[bank]-at);
        met.sums[2]+=stall;
        met.sums[3]+=(stall>0);
        met.bank[bank]=at+stall+sense;
        if (s->append(s->units[bank], s->acquire(tag, static_cast<Id>(lanes))))
            s->reads.push(at + sense, bank);
    }

    Time next_time() const noexcept {
        return std::min(s->reads.time(), std::min(s->transmissions.time(), s->acks.time()));
    }

    // Pop exactly one event. -1 denotes either internal work or an empty queue.
    Time step() noexcept {
        State& a = *s;
        const Time r = a.reads.time(), x = a.transmissions.time(), w = a.acks.time();
        if (r <= x && r <= w) {
            if (r == never) return -1;
            const Id bank = a.reads.pop().id;
            Id id=bank;
            if(!met.flat){
                Queue& unit=a.units[bank];
                id=a.take(unit);
                if(unit.first)a.reads.push(r+sense,bank);
            }
            // 20,000 is divisible by 16: bank % 16 == page % 16.
            const Id ch = met.flat?met.route[id]:bank%channels;
            Time delay=std::max(Time(0),met.channel[ch]-r);
            Time duration=a.nodes[id].lanes*lane_tx;
            met.sums[4]+=delay;
            met.sums[5]+=duration;
            met.channel[ch]=r+delay+duration;
            if (a.append(a.links[ch], id)) a.transmissions.start(r, ch, a.nodes[id].lanes);
            return -1;
        }
        if (x <= w) {
            const Id ch = a.transmissions.pop();
            Queue& link = a.links[ch];
            const Id id = a.take(link);
            if (link.first) a.transmissions.start(x, ch, a.nodes[link.first].lanes);
            const Time duration = a.nodes[id].lanes * lane_write;
            met.sums[6]+=std::max(Time(0),a.sink-x);
            met.sums[7]+=duration;
            a.sink = std::max(a.sink, x) + duration;
            a.scheduled += duration;
            a.acks.push(a.sink, id);
            return -1;
        }
        const Id id = a.acks.pop().id;
        a.nodes[id].next = a.free_head;
        a.free_head = id;
        return static_cast<Time>(a.nodes[id].tag);
    }

    // Call once all events <= now have been stepped. Every reserved future
    // write has already cleared the link, so the remaining tail has no holes.
    Time busy(Time now) const noexcept {
        assert(now >= 0 && now < next_time());
        return s->scheduled - std::max<Time>(0, s->sink - now);
    }
};

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <vector>
using T = int64_t;
static constexpr double hz=3e9;
static constexpr int qd=20000, bits=21;
static T tt(double ms){return llround(hz*ms);}
struct Group {
    int left=0,records=0;
    T ready=0;
};
struct Batch {
    int row,n,records,offset,refs,issued=0,returned=0,queued=0,scored=0;
    T admit=0,front=0,publish=0,first=-1,last=-1;
    std::vector<Group> groups;
};
extern "C" int buffered(int nb, int grain, int cap, int window, const double* meta,
    const double *work,const int *pages,const int *refs,const uint8_t *lanes,double *log,double *stats){
    assert(nb>0 && nb<=(1<<(31-bits)) && window>0 && grain>0 && cap>=grain);
    window=std::min(window,nb);
    Controller io;
    T payload=0;
    std::vector<Batch> a(nb);
    std::deque<std::pair<int,int>> ready;
    int total=0,maxqd=0,peak=0,issue=0,live=0,used=0,published=0,finished=0;
    int64_t received=0;
    for(int k=0;k<nb;k++){
        auto& b=a[k];auto m=meta+k*10;
        b.row=m[0];b.n=m[1];b.records=m[2];b.offset=m[3];b.refs=total;total+=b.n;
        assert(b.n<(1<<bits) && b.n>0 && b.records>0);
        for(int i=0;i<b.n;i+=grain)b.groups.push_back({std::min(grain,b.n-i)});
    }
    // Reserve a full group at first issue, including the partially filled tail.
    // Receive ACK restores QD only. Merge and release restore the HBM slots.
    T last=0,saturated=0,starved=0,blocked=0,active=0,now=0;
    double depth=0;
    auto credits=[&](){
        return a[issue].issued % grain==0 ? grain : 0;
    };
    auto account=[&](T t){
        T dt=t-last; assert(dt>=0); last=t;
        depth+=live*double(dt);
        if(live)active+=dt;
        if(live==qd)saturated+=dt;
        else if(issue<published && used+credits()>cap)blocked+=dt;
        else starved+=dt;
    };
    auto fill=[&](T t){
        while(issue<published && live<qd){
            int add=credits();
            if(used+add>cap)break;
            auto& b=a[issue]; if(b.first<0)b.first=t;
            int length=lanes[b.refs+b.issued];
            io.submit(t,pages[b.offset+b.issued],(issue<<bits)|b.issued,length);
            payload+=length*1024;
            ++live;used+=add;
            if(++b.issued==b.n)++issue;
        }
        maxqd=std::max(maxqd,live);peak=std::max(peak,used);
    };
    auto advance=[&](T end, bool stop_ready=false){
        for(;;){
            T t=io.next_time();
            if(t>end || t==INT64_MAX)break;
            auto tag=io.step(); if(tag<0)continue;
            account(t);
            --live; ++received;
            int k=tag>>bits,idx=tag&((1<<bits)-1);
            auto& b=a[k];
            int j=idx/grain;
            auto& s=b.groups[j];

            ++b.returned;
            s.records+=refs[b.refs+idx];
            if(b.returned==b.n)b.last=t;
            if(!--s.left){
                s.ready=t;
                while(b.queued<int(b.groups.size()) && !b.groups[b.queued].left)
                    ready.emplace_back(k,b.queued++);
            }
            fill(t);
            if(stop_ready && !ready.empty()){end=t;break;}
        }
        assert(end!=INT64_MAX && end>=now);
        now=end;account(end);
    };
    // First W admissions occur at time zero. Any completed batch admits
    // one new batch, independently of its own ordinal in the input.
    int events=0;
    while(finished<nb){
        if(ready.empty() && published<std::min(finished+window,nb)){
            auto& b=a[published];
            assert(b.admit<=now);
            b.front=now;
            advance(now+tt(meta[published*10+4]));
            b.publish=now;++published;fill(now);
            continue;
        }
        T startwait=now;
        if(ready.empty())advance(INT64_MAX,true);
        assert(!ready.empty());
        auto [k,j]=ready.front();ready.pop_front();
        auto& b=a[k];auto& s=b.groups[j];auto m=meta+k*10;
        auto w=work+(int(m[9])+j)*6;
        assert(!s.left && s.ready<=now && j==b.scored);
        ++b.scored;
        int np=std::min(grain,b.n-j*grain);
        T start=now;
        advance(now+tt(w[0]+w[3]));
        double frac=double(s.records)/b.records;
        T core=now,free=tt(frac*m[5]+w[1]),busy=std::max(free,tt(frac*m[6]+w[4]));
        assert(free>0);
        T base=io.busy(now);
        // During real receiver writes run at the E017 busy rate. The new
        // lower bound is monotone, so no page is ever simulated past a release.
        double loss=1.-double(free)/busy;
        T end=core+free;
        do{
            advance(end);
            end=core+free+llround(loss*(io.busy(now)-base));
        }while(end>now);
        T done=now;
        assert(done>=core+free && done<=core+busy+1);
        advance(now+tt(w[2]));
        assert(used>=grain);
        double r[]={double(b.row),double(j),b.admit/hz,b.front/hz,b.publish/hz,b.first/hz,
          s.ready/hz,start/hz,core/hz,done/hz,now/hz,(start-startwait)/hz,
          (done-core-free)/hz,double(used),double(np),double(s.records),free/hz,busy/hz,
          j==0?m[7]:0.,w[3],w[4],w[5],w[1],j==0?m[8]:0.,double(live),double(b.returned)};
        std::copy(r,r+26,log+26*events++);
        used-=grain;fill(now);
        if(b.scored==int(b.groups.size())){
            assert(b.returned==b.n && b.last<=now);
            if(finished+window<nb)a[finished+window].admit=now;
            ++finished;
        }
    }
    assert(total==received && !used && !live && io.next_time()==INT64_MAX && io.busy(now)==payload);
    double values[]={now/hz,active/hz,blocked/hz,starved/hz,saturated/hz,depth/hz,
                    double(peak),double(maxqd),double(received),io.busy(now)/hz};
    std::copy(values,values+10,stats);
    return events;
}

// All addresses ready. No GPU or receive-slot lease; preserve page order,
// rolling QD, bank FIFO, channel arbitration and final receive ACK.
extern "C" void supply(int count,const int* pages,const uint8_t* lanes,double* stats){
    Controller io;
    int issued=0,done=0,depth=0;
    T now=0,qd_ticks=0,saturated=0;
    while(done<count){
        while(issued<count&&depth<qd){
            io.submit(now,pages[issued],issued,lanes[issued]);
            ++issued;++depth;
        }
        T next=io.next_time();assert(next!=INT64_MAX&&next>=now);
        qd_ticks+=(next-now)*depth;
        if(depth==qd)saturated+=next-now;
        now=next;
        if(io.step()>=0){++done;--depth;}
    }
    assert(!depth&&done==issued&&io.next_time()==INT64_MAX);
    double result[]={now/hz,now/hz,0.,(now-saturated)/hz,saturated/hz,
                     qd_ticks/hz,0.,double(qd),double(done),io.busy(now)/hz};
    std::copy(result,result+10,stats);
}
