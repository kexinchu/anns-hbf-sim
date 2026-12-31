#pragma once
#include "sg3_profile.hpp"
#include "gpu_ftl.hpp"
#include <array>
#include <bitset>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

// An immutable corpus and one relocation per die in this experiment. The GPU
// selects the source and spare. Replay models the device work and version times.
namespace sg3 {
class Refresh {
    static constexpr U group_mask=7ull<<8, spare_min=1024*256;
    static constexpr U program_ps=100000000, erase_ps=1000000000, ecc_ps=100000;
    struct Move {
        U epoch=0,key=0,target=0,die=0,requested=0,started=0,commit=0,erased=0;
        U copies=0,old_refs=0,refs_at_commit=0,new_reads=0,active=0,drain=0;
        U blocked_at=0,begin=0,erase_begin=0;
        bool waiting=false,retiring=false,prepared=false;
        std::bitset<2048> valid;
    };
    std::vector<Move> jobs;
    std::array<Move*,64> owner{};
    std::array<U,64> outstanding{};
    std::vector<Move*> source;
    std::array<bool,64> stop{};
    std::string policy;
    unsigned width=8;
    bool sliced=false,automatic=false,foreground=true;
    EventQueue& q;
    std::function<Tick(BankKey)> core;
    std::function<void(unsigned)> wake;
    std::ofstream history, snapshots, launches;
    U ack_count=0;
    U tr,backlog=0,pending_pages=0;
    static void check(bool ok,const char* msg) {if(!ok)throw std::invalid_argument(msg);}
    static U base(U k) {return k&~group_mask;}
    static U key(U p) {return ((p>>16)<<8)|(p&255);}
    static U offset(U p) {return (p>>8)&2047;}
    static U die_id(U k) {return (k&15)*4+((k>>4)&3);}
    U now() const {return q.now().value;}
    template<class F> void at(U time,F f) {q.schedule_at(Tick{time},EventPhase::Completion,std::move(f));}
    void log(const Move& j,const char* stage) {
        history<<j.epoch<<','<<j.key<<','<<j.target<<','<<j.die<<','<<stage<<','<<now()
               <<','<<j.copies<<','<<j.old_refs<<','<<outstanding[j.die]<<','<<ack_count<<'\n';
    }
    void pause(Move& j) {
        check(!stop[j.die] && !j.waiting,"nested die pause");
        stop[j.die]=j.waiting=true;
        j.blocked_at=now();
        log(j,"pause");
        if(!outstanding[j.die])start(j);
    }
    void resume(Move& j) {
        check(stop[j.die] && !j.waiting,"bad die resume");
        stop[j.die]=false;
        wake(unsigned(j.key&15));
    }
    void start(Move& j) {
        check(j.waiting && !outstanding[j.die],"maintenance overlapped foreground handoff");
        j.waiting=false;
        if(!j.started)j.started=now();
        j.drain+=now()-j.blocked_at;
        j.begin=now();
        if(j.retiring) {
            check(j.commit && !j.old_refs && j.valid.all(),"live old version");
            j.erase_begin=now();
            log(j,"erase");
            at(now()+erase_ps*(8/width),[this,&j]{
                j.erased=now();
                j.active+=now()-j.begin;
                log(j,"free");
                resume(j);
            });
        } else if(automatic && !j.prepared) {
            j.prepared=true;
            log(j,"autoerase");
            at(now()+erase_ps,[this,&j]{
                j.active+=now()-j.begin;
                copy(j);
            });
        } else copy(j);
    }
    U transfer(const Move& j) {
        U finish=now();
        for(unsigned i=0;i<width;++i) {
            // Same public stripe. Consecutive pages visit distinct planes.
            const auto lane=unsigned((j.key&255)/64+((j.copies+i)%8)*4);
            finish=std::max(finish,core({unsigned(j.key&15),unsigned(j.die%4),lane}).value);
        }
        return finish;
    }
    void copy(Move& j) {
        check(!outstanding[j.die] && stop[j.die] && !j.commit,"invalid copy");
        j.begin=now();
        log(j,"sense");
        at(now()+tr,[this,&j]{
            at(transfer(j)+ecc_ps,[this,&j]{
                at(transfer(j)+program_ps,[this,&j]{written(j);});
            });
        });
    }
    void written(Move& j) {
        const U work=now()-j.begin;
        j.active+=work;
        for(unsigned i=0;i<width;++i) {
            check(!j.valid[j.copies],"duplicate program");
            j.valid.set(j.copies++);
        }
        log(j,"program");
        if(j.copies==2048) {
            check(j.valid.all(),"partial group");
            j.commit=now();
            j.refs_at_commit=j.old_refs;
            log(j,"commit");
            if(j.old_refs)resume(j);
            else {
                j.retiring=j.waiting=true;
                j.blocked_at=now();
                start(j);
            }
        } else if(sliced && foreground) {
            resume(j);
            at(now()+work,[this,&j]{pause(j);});
        } else copy(j);
    }
public:
    std::array<U,32> publish_fee{},cq_fee{};
    Refresh(std::string mode,const std::filesystem::path& plan,EventQueue& events,U sense)
        :source(1u<<19),policy(std::move(mode)),q(events),tr(sense) {
        check(policy=="meta" || policy=="batch8" || policy=="slice8" ||
              policy=="slice1" || policy=="auto8","invalid maintenance mode");
        automatic=policy=="auto8";
        sliced=automatic || policy=="slice8" || policy=="slice1";
        width=policy=="slice1"?1:8;
        std::ifstream f(plan);
        check(f.good() && std::filesystem::file_size(plan)<=65536,"invalid maintenance plan");
        char c;
        while(f.get(c))check((c>='0' && c<='9') || c==' ' || c=='\n' || c=='\r' || c=='\t',
                             "invalid maintenance integer");
        check(f.eof(),"unreadable maintenance plan");
        f.clear();f.seekg(0);
        U epoch,k,t,n;
        for(U i=0;i<32;++i) {
            check(bool(f>>epoch>>k>>t) && epoch==i+1 && k<3000000000 && t<3000000000,"bad GPU cost");
            publish_fee[i]=k;cq_fee[i]=t;
        }
        check(bool(f>>n) && n>0 && n<=64,"bad relocation count");
        jobs.reserve(n);
        for(U i=0;i<n;++i) {
            check(bool(f>>epoch>>k>>t) && epoch>=1 && epoch<=32 && k<36864 && ((k>>8)*65536+(k&255))<9375000 &&
                  t>=spare_min && t<(1u<<19) && t==base(t) && (k&255)==(t&255),"bad relocation");
            const U die=die_id(k);
            check(!owner[die] && !source[base(k)],"this trace requires one relocation per die");
            jobs.emplace_back();
            auto& j=jobs.back();
            j.epoch=epoch;j.key=k;j.target=t;j.die=die;
            owner[die]=source[base(k)]=&j;
        }
        f>>std::ws;
        check(f.eof(),"extra relocation input");
    }
    void bind(std::function<Tick(BankKey)> x,std::function<void(unsigned)> w,const std::filesystem::path& out) {
        core=std::move(x);wake=std::move(w);
        check(!std::filesystem::exists(out/"moves.csv"),"moves already exist");
        history.exceptions(std::ios::badbit|std::ios::failbit);
        history.open(out/"moves.csv");
        history<<"epoch,key,target,die,stage,ps,pages,refs,reads,acks\n";
        snapshots.exceptions(std::ios::badbit|std::ios::failbit);
        launches.exceptions(std::ios::badbit|std::ios::failbit);
        snapshots.open(out/"snapshots.csv");launches.open(out/"launches.csv");
        snapshots<<"epoch,ticks,acks\n";launches<<"epoch,ticks,acks\n";
    }
    bool stopped(U page) const {return stop[die_id(page)];}
    void handoff(U page) {
        check(!stopped(page),"read issued into blocked die");
        ++outstanding[die_id(page)];
    }
    void delivered(U page) {
        U id=die_id(page);
        check(outstanding[id]>0,"die read underflow");
        if(!--outstanding[id] && owner[id] && owner[id]->waiting)start(*owner[id]);
    }
    void launch(U epoch,U ticks) {
        launches<<epoch<<','<<ticks<<','<<ack_count<<'\n';
        if(policy=="meta")return;
        for(auto& j:jobs)if(j.epoch==epoch) {
            at(ps_ceil(ticks),[this,&j]{
                check(!j.requested,"duplicate threshold");
                j.requested=now();
                log(j,"request");
                pause(j);
            });
        }
    }
    // One atomic SQ snapshot per group. Its references cover commands that
    // have not yet made it past the common issue port.
    void snapshot(std::vector<gpu_ftl::PageCommand>& cmds,U first,U count,U epoch,U ticks) {
        snapshots<<epoch<<','<<ticks<<','<<ack_count<<'\n';
        for(U i=first;i<first+count;++i) {
            auto& cmd=cmds[i];
            U page=cmd.page(),k=key(page);
            check(page<9375000,"input outside immutable index");
            auto* j=source[base(k)];
            if(!j)continue;
            if(!j->commit)++j->old_refs;
            else {
                check(j->valid[offset(page)],"unwritten target page");
                U mapped=(j->target>>8)*65536+(page%524288);
                check(base(key(mapped))==j->target && offset(mapped)==offset(page),"bad offset");
                cmd=gpu_ftl::encode(mapped,cmd.destination,cmd.epoch);
                ++j->new_reads;
            }
        }
    }
    void acknowledge(U logical,U physical,U ticks) {
        ++ack_count;
        auto* j=source[base(key(logical))];
        if(physical!=logical) {
            check(j && j->commit && base(key(physical))==j->target &&
                  offset(physical)==offset(logical) && j->valid[offset(physical)],"bad logical payload");
        } else if(j) {
            check(j->old_refs && !j->erased,"stale source read");
            if(!--j->old_refs && j->commit) {
                j->retiring=true;
                at(ps_ceil(ticks),[this,j]{pause(*j);});
            }
        }
    }
    void drain() {
        foreground=false;
        if(policy!="meta")for(auto& j:jobs){
            if(!j.erased)++backlog;
            pending_pages+=2048-j.copies;
        }
        q.run();
        for(auto n:outstanding)check(!n,"undrained die");
        for(auto& j:jobs)check(!j.old_refs && !stop[j.die] &&
             (policy=="meta" || (j.erased && j.valid.all() && j.erase_begin>=j.commit)),"missing retirement");
        history.close();snapshots.close();launches.close();
    }
    void stats(std::ostream& o,U end) const {
        U work=0,wait=0,refs=0,remapped=0,done=end;
        for(auto& j:jobs) {
            work+=j.active;wait+=j.drain;refs+=j.refs_at_commit;remapped+=j.new_reads;
            done=std::max(done,j.erased*3);
        }
        U count=policy=="meta"?0:jobs.size();
        o<<",\"maintenance\":\""<<policy<<"\",\"moves\":"<<count<<",\"width\":"<<width
         <<",\"maintenance_pages\":"<<count*2048<<",\"old_erases\":"<<count*8
         <<",\"target_erases\":"<<(automatic?count*8:0)<<",\"die_work_ps\":"<<work
         <<",\"quiesce_ps\":"<<wait<<",\"old_at_commit\":"<<refs<<",\"remapped\":"<<remapped
         <<",\"backlog\":"<<backlog<<",\"pending_programs\":"<<pending_pages<<",\"drain_ticks\":"<<done;
    }
};
}
