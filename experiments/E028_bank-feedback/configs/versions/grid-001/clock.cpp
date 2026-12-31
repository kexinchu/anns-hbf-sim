// Adapted from E022 confirm-001. GPU and HBF share a causal clock, 3e9 ticks/ms.
// Only after feedback completes is a tile's suffix list visible to fill().
#include "bank.hpp"
#include <cmath>
#include <deque>
#include <vector>
using T=int64_t;
constexpr double hz=3.e9;
constexpr int slab=524288, qd=20000, suffix=1<<30, bits=21;
static T ticks(double ms){return llround(ms*hz);}
struct Tile{int left, need=0, refs=0; T ready=0, published=0;};
struct Segment{int left=0, refs=0; T ready=0;};
struct Batch{
    int n=0,off=0,sent=0,queued=0,scored=0;
    T admit=0,front=0,published=0,first=-1;
    std::vector<Tile> tiles;
    Segment s[2];
    int prefix_hits=0,need=0,hits=0,live_refs=0,ng=0;
    T wire=0,useful=0,initial=0,decide=0,dispatch=0,score=0,other=0,stall=0;
    double lag=0, return_to_issue=0, qd_wait=0;
    std::vector<T> initial_ack;
};
struct Range{int k,i,end;};
extern "C" void run(int nb,int P,int grain,int slots,double dispatch_us,const double* m,
    const double* work,const int* pages,const uint8_t* masks,const uint16_t* refs,
    const uint8_t* keep,const uint16_t* survive,double* log,double* stats){
    assert(P>0 && P<=1024 && !(P%64) && slab%grain==0 && nb<=32);
    const bool phased=P<1024,ideal=slots==3;
    Controller io(ideal?2:slots);
    std::deque<std::pair<int,int>> ready,feedback;
    std::deque<Range> todo;
    std::vector<Batch> a(nb);
    int live=0,issue=0,published=0,done=0,used=0,peak=0,maxlive=0,groups=0;
    T now=0,last=0,wait=0,wire=0,requests=0,acks=0,front=0;
    double area=0;
    int low[16]={},span[16]={},count[16]={};
    for(int u=1;u<16;u++){
        low[u]=__builtin_ctz(u);span[u]=32-__builtin_clz(u)-low[u];count[u]=__builtin_popcount(u);
    }
    for(int k=0;k<nb;k++){
        auto &b=a[k]; b.n=m[10*k+1];b.off=m[10*k+3];
        assert(b.n>slab && b.n<=2*slab && m[10*k+9]==k*2 && !m[10*k+5] && !m[10*k+6]);
        for(int i=0;i<b.n;i+=grain)b.tiles.push_back({std::min(b.n-i,grain)});
        for(int j=0;j<2;j++)b.s[j].left=std::min(slab,b.n-j*slab);
    }
    auto account=[&](T t){assert(t>=last);area+=(t-last)*double(live);last=t;};
    auto send=[&](int k,int i,bool extra,T t){
        auto& b=a[k];int p=b.off+i;
        int mask=extra?keep[p]:masks[p];
        int width=extra?16-P/64:P/64;
        assert(mask && mask<16);
        int offset=(extra?4*P/64:0)+low[mask]*width;
        bool hit=io.submit(t,pages[p],(extra?suffix:0)|(k<<bits)|i,offset,span[mask]*width,extra&&ideal);
        if(extra){
            assert(b.initial_ack[i]>0 && b.initial_ack[i]<=b.tiles[i/grain].ready);
            assert(t>=b.tiles[i/grain].published);
            b.return_to_issue+=(t-b.initial_ack[i])/hz;
            b.qd_wait+=(t-b.tiles[i/grain].published)/hz;
            b.hits+=hit;
        }else b.prefix_hits+=hit;
        b.wire+=span[mask]*width*64;
        b.useful+=count[mask]*width*64;
        if(!extra)b.initial+=count[mask]*1024;
        live++;requests++;
    };
    auto fill=[&](T t){
        while(live<qd){
            if(!todo.empty()){
                auto &r=todo.front();
                while(r.i<r.end && !keep[a[r.k].off+r.i])++r.i;
                if(r.i<r.end)send(r.k,r.i++,true,t);
                if(r.i==r.end)todo.pop_front();
            }else if(issue<published){
                auto &b=a[issue];
                if(!(b.sent%slab)){if(used==2)break;++used;}
                if(b.first<0){b.first=t;if(phased)b.initial_ack.resize(b.n);}
                send(issue,b.sent++,false,t);
                if(b.sent==b.n)++issue;
            }else break;
        }
        peak=std::max(used,peak);maxlive=std::max(live,maxlive);
    };
    auto finish_pages=[&](int k,int j,int n,T t){
        auto& b=a[k];auto &s=b.s[j]; s.left-=n;assert(s.left>=0);
        if(!s.left){
            s.ready=t;
            while(b.queued<2 && b.s[b.queued].left==0)ready.emplace_back(k,b.queued++);
        }
    };
    auto advance=[&](T end,bool stop=false){
        for(;;){
            T t=io.next_time();
            if(t>end || t==INT64_MAX)break;
            T tag=io.step();
            if(tag<0)continue;
            account(t); --live; ++acks;
            int k=(tag&~suffix)>>bits,i=tag&((1<<bits)-1);
            auto &b=a[k];int j=i/slab;
            if(!phased || (tag&suffix))finish_pages(k,j,1,t);
            else{
                auto &g=b.tiles[i/grain];
                b.initial_ack[i]=t;g.refs+=refs[b.off+i];b.s[j].refs+=refs[b.off+i];
                g.need+=keep[b.off+i]!=0;
                b.live_refs+=survive[b.off+i];
                if(!--g.left){g.ready=t;feedback.emplace_back(k,i/grain);}
            }
            fill(t);
            if(stop && (!ready.empty() || !feedback.empty())){end=t;break;}
        }
        assert(end!=INT64_MAX && end>=now);now=end;account(now);
    };
    auto compute=[&](double free_ms,double busy_ms,Batch& b){
        T free=ticks(free_ms),busy=std::max(free,ticks(busy_ms));
        if(!free)return T(0);
        // Shared receiver interference as in E022. Advance only as far as proved necessary.
        T start=now,base=io.busy(now),end=now+free;
        double loss=1.-double(free)/busy;
        do{advance(end);end=start+free+llround(loss*(io.busy(now)-base));}while(end>now);
        assert(now<=start+busy+1);
        b.stall+=now-start-free;
        return free;
    };
    while(done<nb){
        if(ready.empty() && feedback.empty() && published<std::min(done+2,nb)){
            auto &b=a[published];b.front=now;
            advance(now+ticks(m[10*published+4]));b.published=now;front+=now-b.front;
            ++published;fill(now);continue;
        }
        if(ready.empty() && feedback.empty()){T t=now;advance(INT64_MAX,true);wait+=now-t;}
        if(!feedback.empty()){
            auto [k,u]=feedback.front();feedback.pop_front();
            auto& b=a[k];auto &g=b.tiles[u];assert(!g.left);
            int i=u*grain,j=i/slab,z=std::min(b.n,i+grain);
            const double* w=work+(2*k+j)*7;
            double frac=g.refs/w[6];
            // A separate feedback fence and completion check for each tile.
            T cost=ticks(dispatch_us/1000);b.dispatch+=cost;advance(now+cost);
            b.decide+=compute(frac*w[4],frac*w[5],b);
            ++b.ng;++groups;b.lag+=(now-g.ready)/hz;
            b.need+=g.need;g.published=now;
            if(g.need)todo.push_back({k,i,z});
            finish_pages(k,j,z-i-g.need,now);fill(now);continue;
        }
        assert(!ready.empty());
        auto [k,j]=ready.front();ready.pop_front();
        auto& b=a[k];auto& s=b.s[j];assert(s.ready<=now && !s.left && j==b.scored);
        const double* w=work+(2*k+j)*7;
        assert(!phased || s.refs==int(w[6]));
        T start=now;advance(now+ticks(w[0]));b.other+=now-start;
        b.score+=compute(w[1],w[2],b);
        start=now;advance(now+ticks(w[3]));b.other+=now-start;
        --used;assert(used>=0);fill(now);
        if(++b.scored==2){
            if(done+2<nb)a[done+2].admit=now;
            ++done;wire+=b.wire;
            std::vector<T>().swap(b.initial_ack);
            if(!phased)b.live_refs=m[k*10+2];
            double row[]={b.admit/hz,b.front/hz,b.published/hz,b.first/hz,b.s[0].ready/hz,b.s[1].ready/hz,
              now/hz,double(b.n),double(b.prefix_hits),double(b.need),double(b.hits),double(b.live_refs),
              double(b.wire),double(b.useful),double(b.initial),double(b.ng),b.lag,b.decide/hz,b.dispatch/hz,
              b.score/hz,b.other/hz,b.stall/hz,b.return_to_issue,b.qd_wait};
            std::copy(row,row+24,log+24*k);
        }
    }
    assert(!used && !live && todo.empty() && feedback.empty() && ready.empty() && issue==nb);
    assert(acks==requests && io.next_time()==INT64_MAX && io.busy(now)==wire);
    double stat[]={now/hz,front/hz,wait/hz,area/now,double(peak),double(maxlive),double(acks),double(groups)};
    std::copy(stat,stat+8,stats);
}
