// One flow of ordered GPU calls. A different engine publishes groups only
// after front completion and physical slot reuse, in SQ order. All public
// timestamps are 1/3 ps. SG3 events are integral ps.
struct Part {
    U batch,group,count,front_fee,pre,free,busy,post,publish_fee;
    U offset=0,left=0,issued=0,visible=0,first=0,last=0,ready=0,end=0;
};
struct Batch {U admit=0,front=0,publish=0,begin=0;};
template <typename Media> int run(char** argv) {
    U k=std::stoul(argv[2]),lead=std::stoul(argv[3]),rep=std::stoul(argv[4]);
    require(k>=2 && k<=32 && lead<=k && lead>0 && rep<2,"parameters");
    const U gate=0;
    const std::string mode=argv[8];
    const U period=std::stoul(argv[9]),watermark=std::stoul(argv[10]);
    require(k==4 && lead==3 && period>=3000 && watermark<=100 &&
            (mode=="base" || mode=="static" || mode=="phase" || mode=="guard" || mode=="ahead" || mode=="cross"),"policy");
    const U grain=1048576/k,qd=gpu_ftl::credit_limit,nb=16;
    auto out=fs::path(argv[7]);require(fs::create_directory(out),"output exists");
    std::vector<Part> g;
    std::vector<Batch> b(nb);
    std::ifstream fsin(argv[6]);std::string line;
    std::getline(fsin,line);
    U total=0;
    while(std::getline(fsin,line)) {
        std::replace(line.begin(),line.end(),',',' ');std::istringstream is(line);
        Part p{};U r;
        require(bool(is>>r>>p.batch>>p.group>>p.count>>p.front_fee>>p.pre>>p.free>>p.busy>>p.post>>p.publish_fee),"fees");
        if(rep!=r)continue;
        require(p.batch<nb && p.count>0 && p.count<=grain && p.busy>=p.free && p.free,"group bounds");
        if(!p.group)b[p.batch].begin=g.size();
        p.offset=total;p.left=p.count;total+=p.count;g.push_back(p);
    }
    U ng=g.size();require(total==11559448 && g.back().batch==nb-1,"page count");
    std::vector<U> prices(ng);
    std::string payment=argv[11];
    if(payment.ends_with(".csv")){
        std::ifstream fees(payment); require(bool(fees),"extra prices missing");
        std::getline(fees,line);U at=0;
        while(std::getline(fees,line)){
            std::replace(line.begin(),line.end(),',',' ');std::istringstream data(line);
            U r,x,y,z;require(bool(data>>r>>x>>y>>z),"extra price row");
            if(r!=rep)continue;
            require(at<ng && g[at].batch==x && g[at].group==y,"extra price mismatch");
            prices[at++]=z;
        }
        require(at==ng,"extra prices truncated");
    }else std::fill(prices.begin(),prices.end(),std::stoul(payment));
    std::ifstream sq(argv[5],std::ios::binary);
    std::vector<gpu_ftl::PageCommand> commands(total);
    require(bool(sq.read(reinterpret_cast<char*>(commands.data()),total*sizeof(commands[0]))) && sq.peek()==EOF,"SQ length");
    std::vector<gpu_ftl::Slot> state(k);
    gpu_ftl::Window window{};
    std::vector<std::uint32_t> order;order.reserve(total);
    std::vector<bool> landed(total);
    std::ofstream bell,log;
    log.exceptions(std::ios::failbit|std::ios::badbit);
    bell.exceptions(std::ios::failbit|std::ios::badbit);
    log.open(out/"groups.csv");bell.open(out/"bells.csv");
    bell<<"epoch,first_ordinal,count,visible_ticks,consume_ticks\n";
    log<<"batch,group,pages,admit,front,publish,first,last,ready,start,core,done,end,wait,overlap,slots,live,slot,epoch,offset,dest,visible\n";
    U now=0,port=0,live=0,peak_qd=0,slots=0,peak_slots=0,tail=0,rx_ticks=0,bells=0;
    U issue=0,published=0,finished=0,peak_sink=0,consumed=0;
    std::deque<std::pair<U,Packet>> acks;
    Media media([&](Packet p,U ps) {
        tail=std::max(tail,ps*3)+4096;
        rx_ticks+=4096;acks.emplace_back(tail,p);
        peak_sink=std::max<U>(peak_sink,acks.size());
    });
    auto busy=[&]{return rx_ticks-(tail>now?tail-now:0);};
    // A bell already released keeps its reservation through phase transitions.
    // The next decision uses no future phase boundary or future readiness.
    std::ofstream phase(out/"phase.csv"),dec(out/"decisions.csv");
    phase.exceptions(std::ios::badbit|std::ios::failbit);dec.exceptions(std::ios::badbit|std::ios::failbit);
    phase<<"seq,phase,batch,group,begin,end,rx,issued0,issued1,acked0,acked1,late_acks,live0,live1\n";
    dec<<"seq,ordinal,count,tick,period,next,consumed,published,completed,need,live\n";
    std::vector<std::uint32_t> sentdt,ackdt;
    sentdt.reserve(total);ackdt.reserve(total);
    U seq=0,pstart=0,psink=0,pissued=0,pack=0,late=0,bb=0,jj=0;
    U lastsend=0,lastack=0,bell_next=0;
    std::string kind;
    auto enter=[&](const char* tag,U batch,U j){
        ++seq;kind=tag;bb=batch;jj=j;pstart=now;psink=busy();pissued=window.issued;pack=window.returned;late=0;
    };
    auto leave=[&]{
        phase<<seq<<','<<kind<<','<<bb<<','<<jj<<','<<pstart<<','<<now<<','<<busy()-psink<<','
             <<pissued<<','<<window.issued<<','<<pack<<','<<window.returned<<','<<late<<','
             <<pissued-pack<<','<<live<<'\n';
    };
    auto reserve=[&](U ticket,U n){
        U complete=0,need=0,dt=3000;
        if(kind=="score" && consumed+1<ng && g[consumed+1].batch<published){
            auto& next=g[consumed+1];need=next.count;complete=need-next.left;
        }
        if(mode=="static" || (kind=="score" &&
            (mode=="phase" || (mode=="guard" && need && 100*complete>=watermark*need) ||
             (mode=="cross" && g[issue].batch!=g[consumed].batch) ||
             (mode=="ahead" && issue>consumed+1))))dt=period;
        require(now>=bell_next,"early bell");
        bell_next=now+n*dt;
        dec<<seq<<','<<ticket<<','<<n<<','<<now<<','<<dt<<','<<bell_next<<','<<consumed<<','
           <<published<<','<<complete<<','<<need<<','<<live<<'\n';
    };
    auto next_bell=[&]()->U{return g[issue].issued%gpu_ftl::bell_pages?0:bell_next;};
    auto eligible=[&]{
        auto& a=g[issue];
        return a.batch==finished || !gate || a.group<gate;
    };
    auto available=[&]{
        return issue<ng && g[issue].batch<published && eligible() && live<qd && (g[issue].issued || slots<lead);
    };
    auto visible=[&]{
        auto& a=g[issue];
        if(!a.issued) {
            U base=b[a.batch].publish;
            if(gate && a.group>=gate && a.batch>0)base=std::max(base,g[b[a.batch].begin-1].end);
            if(issue>=lead)base=std::max(base,g[issue-lead].end);
            if(issue)base=std::max(base,g[issue-1].visible);
            a.visible=base+a.publish_fee;
        }
        return a.visible;
    };
    auto fill=[&]{
        if(!available() || now<port || now<visible() || now<next_bell())return;
        auto& a=g[issue];U slot=issue%k,dest=slot*grain;
        auto& s=state[slot];
        if(!a.issued){
            require(s.open(issue+1,a.count),"slot reused");
            a.first=now;peak_slots=std::max(peak_slots,++slots);
        }
        U ordinal=a.offset+a.issued;
        if(a.issued%gpu_ftl::bell_pages==0){
            auto span=std::min<U>(a.count-a.issued,gpu_ftl::bell_pages);
            reserve(ordinal,span);
            require(s.publish(span),"SQ overflow");++bells;
            bell<<issue+1<<','<<ordinal<<','<<span<<','<<a.visible<<','<<now<<'\n';
        }
        auto c=commands[ordinal];
        require(c.epoch==issue+1 && c.destination==dest+a.issued && c.local64%64==0 &&
                (c.channel_width>>4)==4 && c.page()<gpu_ftl::stack_pages && window.issue(1),"SQ command");
        media.offer(Packet{ordinal+1,issue,c.local64|(c.channel_width&15)},sg3::ps_ceil(now));
        require(now-lastsend<=UINT32_MAX,"send delta overflow");
        sentdt.push_back(now-lastsend);lastsend=now;
        port=now+3000;peak_qd=std::max(peak_qd,++live);a.last=now;
        if(++a.issued==a.count)++issue;
    };
    auto advance=[&](U end) {
        for(;;){
            U hw=media.next(),ack=acks.empty()?INF:acks.front().first;
            U send=available()?std::max({now,port,visible(),next_bell()}):INF;
            U t=std::min({hw,ack,send});
            if(t>end || t==INF)break;
            require(t>=now,"time reversal");now=t;
            if(t==hw){media.step();continue;}
            if(t==ack){
                auto p=acks.front().second;acks.pop_front();
                U i=p.round,ordinal=p.id-1;
                auto& a=g[i];auto& c=commands.at(ordinal);
                require(c.epoch==i+1 && p.encoded==(c.local64|(c.channel_width&15)) &&
                    ordinal>=a.offset && ordinal<a.offset+a.count && !landed[ordinal] &&
                    c.destination==i%k*grain+(ordinal-a.offset) &&
                    window.retire(1) && state[i%k].acknowledge(c.epoch,1),"stale or duplicate CQ");
                require(now-lastack<=UINT32_MAX,"ACK delta overflow");
                ackdt.push_back(now-lastack);lastack=now;
                if(ordinal<pissued)++late;
                landed[ordinal]=true;order.push_back(ordinal);
                --live;if(!--a.left)a.ready=now;
            }
            fill();
            if(end==INF && g.at(consumed).ready)return;
        }
        require(end!=INF && end>=now,"GPU blocked");now=end;
    };
    while(finished<nb){
        if(published<std::min(nb,finished+2)){
            enter("front",published,0);auto& x=b[published];x.front=now;
            advance(now+g[x.begin].front_fee);x.publish=now;++published;fill();leave();continue;
        }
        auto i=consumed;auto& a=g.at(i);auto& x=b[a.batch];
        enter("wait",a.batch,a.group);U wait_begin=now;if(!a.ready)advance(INF);leave();
        require(state[i%k].score(i+1) && a.batch==finished,"scoring before landed");
        U start=now;
        enter("pre",a.batch,a.group);advance(now+a.pre);leave();
        U fee=prices[i];enter("fee",a.batch,a.group);if(fee)advance(now+fee);leave();
        enter("score",a.batch,a.group);
        U core=now,base=busy(),end=core+a.free;
        double loss=1.-double(a.free)/a.busy;
        do {advance(end);end=core+a.free+std::llround(loss*(busy()-base));}while(end>now);
        require(now>=core+a.free && now<=core+a.busy+1,"GPU overlap");
        U done=now,overlap=busy()-base;leave();
        enter("post",a.batch,a.group);advance(now+a.post);
        log<<a.batch<<','<<a.group<<','<<a.count<<','<<x.admit<<','<<x.front<<','<<x.publish<<','
           <<a.first<<','<<a.last<<','<<a.ready<<','<<start<<','<<core<<','<<done<<','<<now<<','
           <<start-wait_begin<<','<<overlap<<','<<slots<<','<<live<<','<<i%k<<','<<i+1<<','
           <<a.offset<<','<<i%k*grain<<','<<a.visible<<'\n';
        require(state[i%k].release(i+1),"incorrect score release");
        a.end=now;--slots;++consumed;fill();leave();
        if(consumed==ng || a.batch!=g[consumed].batch){
            if(finished+2<nb)b[finished+2].admit=now;
            ++finished;
        }
    }
    log.close();bell.close();phase.close();dec.close();
    auto write=[&](const char* name,const auto& data){
        require(data.size()==total,"trace missing");
        std::ofstream f(out/name,std::ios::binary);
        f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(data[0]));
        f.close();require(bool(f),"trace write");
    };
    write("send_dt.u32",sentdt);write("ack_dt.u32",ackdt);
    require(window.issued==total && window.returned==total && !slots && !live && order.size()==total,"not drained");
    auto o=media.check(total);
    std::ofstream ack(out/"ack.u32",std::ios::binary);
    ack.write(reinterpret_cast<char*>(order.data()),order.size()*sizeof(order[0]));ack.close();require(bool(ack),"ack write");
    std::ofstream stats(out/"stats.json");
    stats<<"{\"rep\":"<<rep<<",\"tr_us\":2,\"pages\":"<<total<<",\"wall_ticks\":"<<now
         <<",\"rx_ticks\":"<<rx_ticks<<",\"peak_qd\":"<<peak_qd<<",\"peak_sink\":"<<peak_sink
         <<",\"peak_slots\":"<<peak_slots<<",\"bells\":"<<bells<<",\"cq_retired\":"<<order.size()
         <<",\"wire_any_ps\":"<<o.any<<",\"link_busy_ps\":"<<o.wire<<",\"senses\":"<<o.sense
         <<",\"cache_hits\":"<<o.hits<<",\"delivered\":"<<o.received<<",\"drained\":true}\n";
    stats.close();require(bool(stats),"stats write");return 0;
}
} // namespace
int main(int argc,char** argv) {
    if(argc!=12)return 2;
    try {using namespace hbf_eventlab;
        return std::string(argv[1])=="detailed"?run<Detailed>(argv):run<Calendar>(argv);
    }catch(std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
