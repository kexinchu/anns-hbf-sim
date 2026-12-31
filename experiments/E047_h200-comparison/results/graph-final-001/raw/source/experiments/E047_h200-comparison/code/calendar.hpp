// Compact event calendar for the E039 immutable, successful SG3 burst path.
// Test against the original StaticBurstStream with the identical driver.
// All internal times are integer ps. All offers are aligned to a ps.
struct Packet { U id, round; unsigned encoded; };
struct Observer {
    U any=0, wire=0, end=0, last=0, sense=0, hits=0, received=0;
};
using Callback=std::function<void(Packet,U)>;
constexpr U INF=UINT64_MAX;
struct Calendar {
    struct Line {unsigned page=UINT32_MAX, refs=0; bool filling=false; U age=0;};
    struct R { Packet pkt; int next=-1; Line* line=nullptr; };
    std::array<R,20001> slots{};
    int vacant=0;
    struct Fifo {int first=-1,last=-1;};
    void put(Fifo& f, int j) {
        if(f.first<0) f.first=j; else slots[f.last].next=j;
        f.last=j;slots[j].next=-1;
    }
    int take(Fifo& f) {int j=f.first; f.first=slots[j].next;return j;}
    struct Lane {Fifo waiting; bool active=false; Line line[2];};
    struct Channel {
        Fifo waiting;
        unsigned inflight=0,receiving=0,egress=0;
        U core[2]={},tx=0;
        bool wake=false, pumping=false, busy=false;
        std::vector<int> ready, port;
    };
    std::array<Lane,2048> lanes{};
    std::array<Channel,16> port{};
    enum Kind : unsigned {Wake, Sensed, Done, Decode, End, Deliver, Admit, Pump};
    struct Event {
        U at,seq;
        unsigned j; Kind k;
        bool operator<(const Event& b)const {
            if(at!=b.at)return at>b.at;
            if((k>=Admit)!=(b.k>=Admit))return k>=Admit;
            return seq>b.seq;
        }
    };
    std::priority_queue<Event> events;
    U now=0,seq=0,age=0;
    Observer o;
    Callback receive;
    explicit Calendar(Callback cb):receive(cb) {
        for(int i=0;i<20001;i++)slots[i].next=i+1;
    }
    U next()const {return events.empty()?INF:events.top().at*3;}
    void schedule(U when,Kind kind,int j) {events.push({when,++seq,unsigned(j),kind});}
    int lane(int i) {return ((slots[i].pkt.encoded>>6)&127)*16+(slots[i].pkt.encoded&15);}
    int ch(int i) {return slots[i].pkt.encoded&15;}
    void offer(Packet p,U ps) {
        now=ps;
        int i=vacant;require(i<20001,"slot overflow");vacant=slots[i].next;
        auto c=p.encoded&15;
        slots[i].pkt=p;put(port[c].waiting,i);send(c);
    }
    void send(int c) {
        auto& v=port[c];
        if(v.wake || v.waiting.first<0 || v.receiving>=16 || v.inflight>=128)return;
        if(now<v.tx){v.wake=true;schedule(v.tx,Wake,c);return;}
        int i=take(v.waiting);
        ++v.inflight;++v.receiving;v.tx=now+63;
        schedule(v.tx+23000,Admit,i);
        if(v.waiting.first>=0)send(c);
    }
    void decode(int i,Line* l) {
        ++l->refs;slots[i].line=l;
        schedule(now+100100,Decode,i);++o.hits;
    }
    void issue(Lane& l) {
        if(l.active || l.waiting.first<0)return;
        Line* s=nullptr;
        for(auto& x:l.line)if(!x.refs && !x.filling && (!s || x.age<s->age))s=&x;
        if(!s)return;
        int i=take(l.waiting);
        *s=Line{slots[i].pkt.encoded,1,true,++age};slots[i].line=s;l.active=true;
        schedule(now+2000000,Sensed,i);++o.sense;
    }
    void admit(int i) {
        int c=ch(i);--port[c].receiving;
        auto& l=lanes[lane(i)];
        for(auto& s:l.line)if(!s.filling && s.page==slots[i].pkt.encoded) {
            decode(i,&s);send(c);return;
        }
        put(l.waiting,i);issue(l);send(c);
    }
    void finish(int i) {
        auto& l=lanes[lane(i)];l.active=false;
        auto* s=slots[i].line;s->filling=false;
        int prev=-1;
        for(int j=l.waiting.first;j>=0;j=slots[j].next) {
            if(slots[j].pkt.encoded!=s->page){prev=j;continue;}
            if(prev<0)l.waiting.first=slots[j].next;else slots[prev].next=slots[j].next;
            if(l.waiting.last==j)l.waiting.last=prev;
            decode(j,s);
        }
        schedule(now+100000,Decode,i);issue(l);
    }
    void request(int c) {
        if(!port[c].pumping){port[c].pumping=true;schedule(now,Pump,c);}
    }
    int oldest(std::vector<int>& list) {
        auto best=list.begin();
        for(auto i=best+1;i!=list.end();++i)
            if(slots[*i].pkt.id<slots[*best].pkt.id)best=i;
        int j=*best;*best=list.back();list.pop_back();return j;
    }
    void pump(int c) {
        auto& v=port[c];v.pumping=false;
        while(!v.ready.empty() && v.egress<8) {
            int j=oldest(v.ready);++v.egress;
            --slots[j].line->refs;v.port.push_back(j);issue(lanes[lane(j)]);
        }
        if(v.busy || v.port.empty())return;
        int j=oldest(v.port);v.busy=true;
        const U until=now+21334;
        o.any+=until-std::max(o.end,now);o.end=until;o.wire+=21334;
        schedule(until,End,c);schedule(until+3000,Deliver,j);
    }
    void step() {
        Event e=events.top();events.pop();now=e.at;int i=e.j;
        switch(e.k) {
        case Wake:port[i].wake=false;send(i);break;
        case Admit:admit(i);break;
        case Sensed:{
            U& t=port[ch(i)].core[(slots[i].pkt.encoded>>6)&1];
            t=std::max(t,now)+32000;schedule(t+2000,Done,i);break;}
        case Done:finish(i);break;
        case Decode:port[ch(i)].ready.push_back(i);request(ch(i));break;
        case Pump:pump(i);break;
        case End:port[i].busy=false;request(i);break;
        case Deliver:{
            int c=ch(i);
            --port[c].egress;--port[c].inflight;++o.received;
            receive(slots[i].pkt,now);
            slots[i].next=vacant;vacant=i;request(c);send(c);break;}
        }
    }
    Observer check(U n) {
        require(events.empty() && o.received==n && o.sense+o.hits==n && o.any<=o.wire,"drain failed");
        for(auto& c:port)require(!c.inflight && !c.receiving && !c.egress && c.waiting.first<0 && !c.busy,"live port");
        for(auto& l:lanes)require(!l.active && l.waiting.first<0 && !l.line[0].refs && !l.line[1].refs,"live plane");
        return o;
    }
};
