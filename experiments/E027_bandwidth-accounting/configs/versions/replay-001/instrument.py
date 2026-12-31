"""Add credit-phase counters to a private copy of the archived E022 clock."""
from pathlib import Path
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def combine(clock,header):
    src=clock.read_text()
    h=header.read_text().replace('#pragma once','')
    h=replace(h,'struct Controller {','''
struct Meter {
    using Tick = std::int64_t;
    bool flat;
    Tick bank[20000], channel[16], sums[8];
    std::uint16_t route[20001];
};
static thread_local Meter met{};
extern "C" void reset_meter(int flat) { met=Meter{};met.flat=flat; }
extern "C" void read_meter(std::int64_t* x){std::copy_n(met.sums,8,x);}
struct Controller {''')
    # Normal path only observes the original queues. The sensitivity redirects
    # completions from bank FIFOs to the original issue's channel after 20 us.
    h=replace(h,'if (s->append(s->units[bank], s->acquire(tag, static_cast<Id>(lanes))))',
    '''met.sums[0]++;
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
        if (s->append(s->units[bank], s->acquire(tag, static_cast<Id>(lanes))))''')
    h=replace(h,'''Queue& unit = a.units[bank];
            const Id id = a.take(unit);
            if (unit.first) a.reads.push(r + sense, bank);''',
    '''Id id=bank;
            if(!met.flat){
                Queue& unit=a.units[bank];
                id=a.take(unit);
                if(unit.first)a.reads.push(r+sense,bank);
            }''')
    h=replace(h,'const Id ch = bank % channels;', '''const Id ch = met.flat?met.route[id]:bank%channels;
            Time delay=std::max(Time(0),met.channel[ch]-r);
            Time duration=a.nodes[id].lanes*lane_tx;
            met.sums[4]+=delay;
            met.sums[5]+=duration;
            met.channel[ch]=r+delay+duration;''')
    h=replace(h,'a.sink = std::max(a.sink, x) + duration;', '''met.sums[6]+=std::max(Time(0),a.sink-x);
            met.sums[7]+=duration;
            a.sink = std::max(a.sink, x) + duration;''')
    line,=[l for l in src.splitlines() if 'variable.hpp' in l]
    src=replace(src,line,h)
    return src+'''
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
'''
