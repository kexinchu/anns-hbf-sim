// Cold 4 KiB page reads. Clocks are in 1/3 ns ticks, link service is exactly 64 ticks.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>
using I = int64_t;
constexpr int Channels=16, Slots=20000, Depth=20000;
constexpr I Sense=60000, Tx=64, Hold=6000000, Inf=std::numeric_limits<I>::max()/3;
using Callback=double(*)(int,int,int,int);

struct E {
    I end; int kind, ch, job;
    bool operator<(const E& b) const {
        if (end!=b.end) return end>b.end;
        if (kind!=b.kind) return kind>b.kind;
        if (ch!=b.ch) return ch>b.ch;
        return job>b.job;
    }
};
struct Isolated { I time=0; std::vector<I> hist; int pages=0; double known_area=0,out_area=0; };
struct Data {
    int nr,nw;
    const I *cpu,*off;
    const int32_t *addr,*kind;
    std::vector<Isolated> isolated;
    std::vector<int> nwrow;
    int idx(int row,int wave)const{return row*nw+wave;}
    Data(int r,int w,const I* c,const I* o,const int32_t* p,const int32_t* k):
        nr(r),nw(w),cpu(c),off(o),addr(p),kind(k),isolated(r*w),nwrow(r,0) {
        std::array<I,Slots> free{};
        for(int row=0;row<r;++row) for(int wav=0;wav<w;++wav){
            int ix=idx(row,wav);auto& prof=isolated[ix];
            I first=off[ix*2],lim=off[ix*2+1];int n=int(lim-first);
            if(!n)continue;
            nwrow[row]=wav+1; prof.pages=n;prof.hist.resize(n+1);
            std::array<I,Channels> link{};
            std::priority_queue<E> queue;
            I now=0,prev=0,cur=first;
            int active=0,known=n;
            while(cur<lim || !queue.empty()){
                while(cur<lim&&active<Depth){
                    int page=addr[cur++],unit=page%Slots,ch=page%Channels;
                    free[unit]=std::max(now,free[unit])+Sense;
                    queue.push({free[unit],0,ch,0});++active;
                }
                E e=queue.top();queue.pop();now=e.end;
                I dt=now-prev; prev=now;
                prof.hist[known]+=dt;
                prof.known_area+=double(dt)*known;prof.out_area+=double(dt)*active;
                if(e.kind==0){link[e.ch]=std::max(now,link[e.ch])+Tx;queue.push({link[e.ch],1,e.ch,0});}
                else {--active;--known;}
            }
            prof.time=now;
            for(I i=first;i<lim;++i)free[addr[i]%Slots]=0;
        }
    }
};
extern "C" Data* cube_prepare(int r,int w,const I*c,const I*o,const int32_t*p,const int32_t*k){return new Data(r,w,c,o,p,k);}
extern "C" void cube_destroy(Data*d){delete d;}
extern "C" void cube_isolate(Data*d,I*out){
    for(int i=0;i<d->nr*d->nw;++i)out[i]=d->isolated[i].time;
}
struct Stat{
    double gpu=0,media=0,dual=0,gpu_media=0,known_area=0,out_area=0,ready_sum=0;
    I reads=0,codes=0,raws=0,ready_n=0,ready95=0,ready_max=0,known95=0,known_max=0,out95=0,out_max=0;
};
enum class State {free,cpu,media};
struct Job{int id=-1,row=-1,wav=0,remaining=0,kind=0; I next=0,stop=0; State state=State::free;};

static void add(std::vector<I>& h,int i,I v){
    if(size_t(i)>=h.size()) h.resize(i+1);
    h[i]+=v;
}
static int pct(const std::vector<I>& h,I total){
    I sum=0;for(size_t i=0;i<h.size();i++){sum+=h[i];if(sum>=.95*total)return int(i);}return 0;
}
struct Sim {
    Data& d;
    int n,w,policy;
    const I* arr; const int32_t* rows; I* done;
    I trim;bool details;
    Callback cb;
    std::vector<Job> jobs;
    std::array<I,Slots> units{};
    std::array<I,Channels> link{};
    std::priority_queue<E> ev;
    std::vector<I> ready_hist,known_hist,out_hist;
    std::vector<int> uses;
    int active[2]{},known=0,nextgroup=0,complete=0,cpu=-1,fast=-1,rr=0;
    I now=0,cpu_end=Inf,fast_end=Inf,deadline=Inf;
    Stat st;
    Sim(Data& d0,int n0,int w0,int p,const I*a,const int32_t*r,I*dn,I t,bool det,Callback cb0):
         d(d0),n(n0),w(w0),policy(p),arr(a),rows(r),done(dn),trim(t),details(det),cb(cb0),jobs(w),uses(d.nr*d.nw){}
    int waitpages()const{return known-active[0]-active[1];}
    void wave_done(Job& j){++j.wav;j.state=State::cpu;}
    void finish(){
        if(cpu_end==now){
            Job& j=jobs[cpu];
            if(j.wav>=d.nwrow[j.row]){
                j.state=State::free;done[j.id]=now;++complete;
            }else{
                int ix=d.idx(j.row,j.wav);
                j.next=d.off[ix*2];j.stop=d.off[ix*2+1];j.remaining=int(j.stop-j.next);
                j.kind=d.kind[j.wav];
                if(now>=trim && j.remaining){
                    int ready=(fast<0?waitpages():0)+j.remaining;
                    ++st.ready_n;st.ready_sum+=ready;st.ready_max=std::max(st.ready_max,I(ready));
                    if(details)add(ready_hist,ready,1);
                }
                if(!j.remaining || policy==2) wave_done(j);
                else {known+=j.remaining;j.state=State::media;}
            }
            cpu=-1;cpu_end=Inf;
        }
        if(fast_end==now){
            Job& j=jobs[fast];int ix=d.idx(j.row,j.wav);auto& z=d.isolated[ix];
            if(now-z.time>=trim){
                st.reads+=z.pages;(j.kind?st.raws:st.codes)+=z.pages;
                st.known_area+=z.known_area;st.out_area+=z.out_area;
                st.known_max=std::max(st.known_max,I(z.pages));st.out_max=std::max(st.out_max,I(std::min(Depth,z.pages)));
                if(details)++uses[ix];
            }
            known-=j.remaining;j.remaining=0;j.next=j.stop;wave_done(j);
            fast=-1;fast_end=Inf;
        }
        while(!ev.empty()&&ev.top().end==now){
            E e=ev.top();ev.pop();
            if(!e.kind){
                link[e.ch]=std::max(now,link[e.ch])+Tx;
                ev.push({link[e.ch],1,e.ch,e.job});
            }else{
                Job& j=jobs[e.job];
                --active[j.kind];--known;
                if(now>trim){++st.reads;(j.kind?st.raws:st.codes)++;}
                if(--j.remaining==0) wave_done(j);
            }
        }
    }
    I next_arrival()const{
        if(nextgroup==n)return Inf;
        for(auto& j:jobs)if(j.state==State::free)return arr[nextgroup];
        return Inf;
    }
    bool launch(){
        for(auto& j:jobs)if(j.state==State::free && nextgroup<n && arr[nextgroup]<=now){
            j.id=nextgroup;j.row=rows[nextgroup++];j.wav=0;j.state=State::cpu;
        }
        if(cpu<0){
            for(int s=0;s<w;s++)if(jobs[s].state==State::cpu&&(cpu<0 || jobs[s].id<jobs[cpu].id))cpu=s;
            if(cpu>=0){
                auto& j=jobs[cpu];
                I dt=d.cpu[j.row*(d.nw+1)+j.wav];
                if(cb){double ms=cb(cpu,j.id,j.row,j.wav);if(ms<0)return false;dt=I(ms*3000000.+.5);}
                cpu_end=now+dt;
            }
        }
        return true;
    }
    void issue(){
        if(fast>=0 || policy==2)return;
        int target=-1,num=0;bool types[2]{};
        for(int s=0;s<w;s++)if(jobs[s].state==State::media&&jobs[s].next<jobs[s].stop){
            target=s;++num;types[jobs[s].kind]=true;
        }
        if(!num){deadline=Inf;return;}
        if(policy==1 && !active[0]&&!active[1] && !types[0]!=!types[1] && cpu>=0){
            auto& g=jobs[cpu];
            if(g.wav<d.nwrow[g.row] && !types[d.kind[g.wav]] && d.isolated[d.idx(g.row,g.wav)].pages){
                if(deadline==Inf)deadline=now+Hold;
                if(now<deadline)return;
            }
        }
        deadline=Inf;
        if(num==1 && ev.empty()){
            auto& j=jobs[target];auto& z=d.isolated[d.idx(j.row,j.wav)];
            if(j.remaining==z.pages){
                I until=now+z.time;
                I next_reveal=cpu_end;
                if(cpu<0 && next_arrival()!=Inf){
                    next_reveal=arr[nextgroup]+(cb?0:d.cpu[rows[nextgroup]*(d.nw+1)]);
                }
                if(next_reveal>until && !(now<trim && until>=trim)){
                    fast=target;fast_end=until;
                    j.next=j.stop;
                    return;
                }
            }
        }
        while(active[0]+active[1]<Depth){
            int selected=-1;
            for(int k=0;k<w;++k){
                int s=(k+rr)%w;auto& j=jobs[s];
                if(j.state==State::media && j.next<j.stop){selected=s;break;}
            }
            if(selected<0)break;
            auto& j=jobs[selected];rr=(selected+1)%w;
            int page=d.addr[j.next++],unit=page%Slots,ch=page%Channels;
            units[unit]=std::max(units[unit],now)+Sense;
            ev.push({units[unit],0,ch,selected});++active[j.kind];
        }
    }
    int run(){
        while(complete<n){
            finish();if(!launch())return 3;
            issue();
            if(complete==n)break;
            I next=std::min({cpu_end,fast_end,deadline,next_arrival(),ev.empty()?Inf:ev.top().end});
            if(next<now||next==Inf)return 1;
            // A padded zero-duration GPU segment can complete at the current tick.
            I interval=std::max<I>(0,next-std::max(now,trim));
            bool media=fast>=0 || !ev.empty();
            if(cpu>=0)st.gpu+=interval;
            if(media)st.media+=interval;
            if(cpu>=0 && media)st.gpu_media+=interval;
            if(active[0] && active[1])st.dual+=interval;
            if(fast<0 && interval){
                int out=active[0]+active[1];
                st.known_area+=double(known)*interval;st.out_area+=double(out)*interval;
                st.known_max=std::max(st.known_max,I(known));st.out_max=std::max(st.out_max,I(out));
                if(details){add(known_hist,known,interval);add(out_hist,out,interval);}
            }
            now=next;
        }
        if(details){
            for(size_t ix=0;ix<uses.size();++ix)if(uses[ix]){
                auto& h=d.isolated[ix].hist;
                for(size_t k=1;k<h.size();++k)if(h[k]){
                    I v=h[k]*uses[ix];add(known_hist,int(k),v);add(out_hist,std::min(Depth,int(k)),v);
                }
            }
            st.known95=pct(known_hist,now-trim);st.out95=pct(out_hist,now-trim);
            st.ready95=pct(ready_hist,st.ready_n);
        }
        return 0;
    }
};
extern "C" int cube_run(Data*d,int n,int w,int mode,const I*arr,const int32_t*rows,I*done,I trim,bool details,Callback cb,Stat* stat){
    Sim run(*d,n,w,mode,arr,rows,done,trim,details,cb);
    int rc=run.run();*stat=run.st;return rc;
}
