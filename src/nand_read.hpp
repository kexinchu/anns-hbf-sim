#pragma once

#include "mqsim_nand.hpp"
#include "sg3_profile.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>

namespace sg3 {
// Read-only HBF media. EventLab's BankCache owns the two physical latch
// payloads, generations, protection and LRU. Track their NAND state against
// the *actual* slot selected by that cache. No second clock or payload store.
class ReadNand {
public:
    struct Command { U id, width, latency; };
    struct Request {
        enum Kind { Miss, Join, Hit } kind=Miss;
        U slot=0, generation=0, command=0, width=0, valid=0, arb_release=0;
        U core_start=0, core_end=0;
    };
    const std::string mode;
    const bool grouped, release_at_sense;
    ReadNand(std::string name,unsigned parallel,const std::filesystem::path& trace)
        :mode(std::move(name)),grouped(mode=="multiplane"),
         release_at_sense(parallel!=1 && mode!="conservative") {
        if(!trace.empty()) {
            log.exceptions(std::ios::badbit|std::ios::failbit);
            log.open(trace);
            log<<"id,channel,die,bank,plane,lane,block,media_row,latch,generation,kind,command,width,"
                 "valid,arb_release,core_start,core_end,unpin\n";
        }
    }

    // Each physical command, including a singleton, gets its execution
    // latency from MQSim. A group shares one sense, never a data transfer.
    Command issue(U width,unsigned row,U duration) {
        check(width && width<=banks*planes && (width==1 || grouped));
        auto delay=mqsim_nand::sense_ps(duration,row,width>1);
        check(delay>0);
        if(width>1) { ++multiplane; grouped_pages+=width; }
        max_group=std::max(max_group,width);
        issued_pages+=width;
        command_ps+=delay;
        return {++commands,width,delay};
    }
    void start(Request& r,PhysicalNandAddress a,CacheFill f,Command cmd,U now) {
        auto& die=dies_.at(die_id(a));
        auto& p=die.planes_.at(a.bank);
        auto& s=p.slots.at(f.slot);
        check(!p.sensing && !s.users && s.state!=Sensing && f.generation.value==s.generation+1);
        check(f.bank.channel==a.channel && f.bank.die==a.die && f.bank.bank==a.bank);
        if(grouped && die.busy) check(die.command==cmd.id && die.row==a.page);
        if(s.state==Valid) ++evictions;
        die.command=cmd.id;
        die.row=a.page;
        p.sensing=true;
        s={Sensing,a.block,a.page,f.generation.value,cmd.id,cmd.width,now,now+cmd.latency,0};
        r.slot=f.slot;
        pin(r,s);
        ++fills;
        peak_sensing=std::max(peak_sensing,++sensing);
        peak_die=std::max(peak_die,++die.busy);
    }
    void complete(const Request& r,PhysicalNandAddress a,U now) {
        auto& die=dies_.at(die_id(a));
        auto& p=die.planes_.at(a.bank);
        auto& s=slot(r,a);
        check(p.sensing && s.state==Sensing && s.valid==now && die.busy && sensing);
        p.sensing=false;
        s.state=Valid;
        --die.busy;
        --sensing;
        sense_ps+=now-s.start;
    }
    void hit(Request& r,PhysicalNandAddress a,U now,bool joined) {
        auto& p=plane(a);
        for(unsigned i=0;i<p.slots.size();++i) {
            auto& s=p.slots[i];
            if(s.state!=Valid || s.block!=a.block || s.row!=a.page) continue;
            check(now>=s.valid && (!joined || now==s.valid));
            r.kind=joined?Request::Join:Request::Hit;
            if(joined) ++joins; else ++hits;
            r.slot=i;
            pin(r,s);
            return;
        }
        throw std::logic_error("EventLab hit has no valid NAND latch");
    }

    // Observe the exact reservation made by DeviceDriver::core_transfer.
    void observe(ChannelId ch, unsigned core, Tick ready, Tick start, Tick end) {
        auto& free=core_free.at(ch).at(core);
        check(start.value==std::max(ready.value,free) && end.value>start.value);
        free=end.value;
        last_start=start.value;
        last_end=end.value;
        ++transfers;
    }
    void transfer(Request& r,U now) const {
        check(now>=r.valid && last_start>=now && last_end>last_start);
        r.core_start=last_start;
        r.core_end=last_end;
    }
    void unpin(const Request& r,PhysicalNandAddress a,U now) {
        auto& s=slot(r,a);
        check(s.state==Valid && now>=r.core_end && r.core_end && s.users);
        if(!--s.users) --pinned;
        ++released;
    }
    void record(const Request& r,PhysicalNandAddress a,U id,U unpin) {
        if(!log.is_open()) return;
        log<<id<<','<<a.channel<<','<<a.die<<','<<(a.bank%banks*dies+a.die)<<','
           <<a.bank/banks<<','<<a.bank<<','<<a.block<<','<<a.page<<','<<r.slot<<','
           <<r.generation<<','<<(r.kind==Request::Miss?"miss":r.kind==Request::Join?"join":"hit")
           <<','<<r.command<<','<<r.width<<','<<r.valid<<','<<r.arb_release<<','
           <<r.core_start<<','<<r.core_end<<','<<unpin<<'\n';
    }
    void finish(U count,U misses,std::ostream& out) {
        for(const auto& d:dies_) {
            check(!d.busy);
            for(const auto& p:d.planes_) {
                check(!p.sensing);
                for(const auto& s:p.slots) check(!s.users && s.state!=Sensing);
            }
        }
        check(!pinned && !sensing && fills==misses && fills==issued_pages &&
              commands-multiplane+grouped_pages==fills && count==fills+joins+hits &&
              count==transfers && count==released);
        if(log.is_open()) log.close();
        out<<",\"nand_mode\":\""<<mode<<"\",\"nand_release\":\""
           <<(release_at_sense?"sense":"core_return")<<"\",\"nand_commands\":"<<commands
           <<",\"nand_multiplane_commands\":"<<multiplane<<",\"nand_grouped_pages\":"<<grouped_pages
           <<",\"nand_max_group\":"<<max_group<<",\"nand_latch_joins\":"<<joins
           <<",\"nand_latch_hits\":"<<hits<<",\"nand_latch_evictions\":"<<evictions
           <<",\"nand_peak_sensing\":"<<peak_sensing<<",\"nand_peak_die_sensing\":"<<peak_die
           <<",\"nand_peak_latches\":"<<peak_latches<<",\"nand_core_transfers\":"<<transfers
           <<",\"nand_command_ps\":"<<command_ps<<",\"nand_plane_sense_ps\":"<<sense_ps
           <<",\"nand_drained\":true";
    }
private:
    enum State { Invalid, Sensing, Valid };
    struct Latch {
        State state=Invalid;
        U block=0,row=0,generation=0,command=0,width=0,start=0,valid=0,users=0;
    };
    struct Plane { std::array<Latch,2> slots; bool sensing=false; };
    struct Die { std::array<Plane,banks*planes> planes_; U busy=0,command=0,row=0; };
    std::array<Die,channels*dies> dies_{};
    std::array<std::array<U,cores>,channels> core_free{};
    U commands=0,multiplane=0,grouped_pages=0,max_group=0,issued_pages=0,command_ps=0,sense_ps=0;
    U joins=0,hits=0,evictions=0,fills=0,pinned=0,peak_latches=0,released=0;
    U sensing=0,peak_sensing=0,peak_die=0,transfers=0,last_start=0,last_end=0;
    std::ofstream log;
    static void check(bool ok) {
        if(!ok) throw std::logic_error("NAND state, timing or ownership invariant failed");
    }
    static unsigned die_id(PhysicalNandAddress a) { return a.channel*dies+a.die; }
    Plane& plane(PhysicalNandAddress a) { return dies_.at(die_id(a)).planes_.at(a.bank); }
    Latch& slot(const Request& r,PhysicalNandAddress a) {
        auto& s=plane(a).slots.at(r.slot);
        check(s.generation==r.generation && s.command==r.command && s.row==a.page && s.block==a.block);
        return s;
    }
    void pin(Request& r,Latch& s) {
        r.generation=s.generation;
        r.command=s.command;
        r.width=s.width;
        r.valid=s.valid;
        if(!s.users++) peak_latches=std::max(peak_latches,++pinned);
    }
};
} // namespace sg3
