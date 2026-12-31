// One flow of ordered GPU calls. A different engine publishes groups only
// after front completion and physical slot reuse, in SQ order. All public
// timestamps are 1/3 ps. SG3 events are integral ps.
template<class T> std::string digest(const std::vector<T>& data) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(data.data()),data.size()*sizeof(T),bytes);
    std::ostringstream out;
    for(auto b:bytes)out<<std::hex<<std::setfill('0')<<std::setw(2)<<int(b);
    return out.str();
}
struct Part {
    U first_ack=0,grant=INF,cap=0,active=0,press=0;
    std::vector<unsigned> cq;
    U batch,group,count,front_fee,pre,free,busy,post,publish_fee;
    U offset=0,left=0,issued=0,visible=0,first=0,last=0,ready=0,end=0;
};
struct Batch {U admit=0,front=0,publish=0,begin=0;};
template <typename Media> int run(char** argv) {
    U k=std::stoul(argv[2]),lead=std::stoul(argv[3]),rep=std::stoul(argv[4]);
    const std::string mode=argv[8];
    const U low=std::stoul(argv[9]),high=std::stoul(argv[10]),sched=std::stoul(argv[11]);
    require((k==4 || k==64) && lead<=k && lead>0 && rep<2 && low<=high && high<=lead &&
            (mode=="fixed" || mode=="phase" || mode=="water"),"parameters");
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
    std::ifstream sq(argv[5],std::ios::binary);
    std::vector<gpu_ftl::PageCommand> commands(total);
    require(bool(sq.read(reinterpret_cast<char*>(commands.data()),total*sizeof(commands[0]))) && sq.peek()==EOF,"SQ length");
    // Only landing metadata changes. The source pair (local64, channel_width)
    // and its position remain intact. Match every E054 K4 SQ record first.
    for(U i=0;i<ng;i++){
        auto& a=g[i];a.cq.reserve(a.count);
        U rel=a.offset-g[b[a.batch].begin].offset;
        for(U j=0;j<a.count;j++){
            auto& c=commands[a.offset+j];
            U pos=rel+j,epoch=3*a.batch+pos/262144+1;
            require(c.epoch==epoch && c.destination==((epoch-1)%4)*262144+pos%262144,"frozen source layout");
            c.epoch=i+1;c.destination=(i%k)*grain+j;
        }
    }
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
    std::ofstream phase(out/"phase.csv"),dec(out/"caps.csv");
    phase.exceptions(std::ios::badbit|std::ios::failbit);dec.exceptions(std::ios::badbit|std::ios::failbit);
    phase<<"seq,phase,batch,group,begin,end,rx,issued0,issued1,acked0,acked1,late_acks,live0,live1\n";
    dec<<"seq,tick,consumed,published,active,ready,cap,frontier,issue,live\n";
    std::vector<std::uint32_t> sentdt,ackdt;
    sentdt.reserve(total);ackdt.reserve(total);
    U seq=0,pstart=0,psink=0,pissued=0,pack=0,late=0,bb=0,jj=0;
    U lastsend=0,lastack=0,frontier=0,cap=0,peak_unscored=0;
    auto grant=[&](U next) {
        auto limit=std::min(ng,consumed+next);
        if(limit>frontier)for(U i=frontier;i<limit;i++)if(!g[i].issued)g[i].grant=now;
        if(limit<frontier)for(U i=limit;i<frontier;i++)if(!g[i].issued)g[i].grant=INF;
        frontier=limit;cap=next;
    };
    std::string kind;
    auto enter=[&](const char* tag,U batch,U j){
        ++seq;kind=tag;bb=batch;jj=j;pstart=now;psink=busy();pissued=window.issued;pack=window.returned;late=0;
        U ready=0;
        if(kind=="pre"){
            U j=consumed+1;
            while(j<ng && g[j].batch<published && g[j].ready){++ready;++j;}
        }
        if(mode=="fixed")grant(lead);
        else if(kind=="front")grant(lead);
        else if(kind=="wait" && !g[consumed].ready)grant(std::min<U>(8,lead));
        else if(kind=="pre")grant(mode=="water" && !ready?high:low);
        require(cap>0 && cap<=lead,"bad depth");
        dec<<seq<<','<<now<<','<<consumed<<','<<published<<','<<slots<<','<<ready<<','<<cap<<','<<frontier<<','<<issue<<','<<live<<'\n';
    };
    auto leave=[&]{
        phase<<seq<<','<<kind<<','<<bb<<','<<jj<<','<<pstart<<','<<now<<','<<busy()-psink<<','
             <<pissued<<','<<window.issued<<','<<pack<<','<<window.returned<<','<<late<<','
             <<pissued-pack<<','<<live<<'\n';
    };
    auto available=[&]{
        return issue<ng && g[issue].batch<published && live<qd && (g[issue].issued || issue<frontier);
    };
    auto visible=[&]{
        auto& a=g[issue];
        if(!a.issued) {
            U base=b[a.batch].publish;
            require(a.grant!=INF,"ineligible");
            base=std::max(base,a.grant);
            if(issue)base=std::max(base,g[issue-1].visible);
            a.visible=base+a.publish_fee;
        }
        return a.visible;
    };
    auto fill=[&]{
        if(!available() || now<port || now<visible())return;
        auto& a=g[issue];U slot=issue%k,dest=slot*grain;
        auto& s=state[slot];
        if(!a.issued){
            require(s.open(issue+1,a.count),"slot reused");
            a.cap=cap;a.active=slots+1;a.press=seq;
            require(a.active<=cap && issue==consumed+slots && a.grant<=now,"illegal launch");
            a.first=now;peak_slots=std::max(peak_slots,++slots);
        }
        U ordinal=a.offset+a.issued;
        if(a.issued%gpu_ftl::bell_pages==0){
            auto span=std::min<U>(a.count-a.issued,gpu_ftl::bell_pages);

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
            U send=available()?std::max({now,port,visible()}):INF;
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
                if(!a.first_ack)a.first_ack=now;
                a.cq.push_back(ordinal);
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
            advance(now+g[x.begin].front_fee);x.publish=now;++published;
            peak_unscored=std::max(peak_unscored,(published==nb?ng:b[published].begin)-consumed);fill();leave();continue;
        }
        auto i=consumed;auto& a=g.at(i);auto& x=b[a.batch];
        enter("wait",a.batch,a.group);U wait_begin=now;if(!a.ready)advance(INF);leave();
        require(state[i%k].score(i+1) && a.batch==finished,"scoring before landed");
        U start=now;
        enter("pre",a.batch,a.group);advance(now+a.pre);leave();
        U fee=sched;enter("fee",a.batch,a.group);if(fee)advance(now+fee);leave();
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
        a.end=now;--slots;++consumed;grant(cap);fill();leave();
        if(consumed==ng || a.batch!=g[consumed].batch){
            if(finished+2<nb)b[finished+2].admit=now;
            ++finished;
        }
    }
    log.close();bell.close();phase.close();dec.close();
    std::ofstream grants(out/"grants.csv");
    grants<<"epoch,grant,first_ack,last_ack,cap,active,seq,ack_sha256\n";
    for(U i=0;i<ng;i++){
        auto& a=g[i];
        require(a.cq.size()==a.count && a.first_ack<=a.ready,"group ACK count");
        grants<<i+1<<','<<a.grant<<','<<a.first_ack<<','<<a.ready<<','<<a.cap<<','<<a.active<<','<<a.press<<','<<digest(a.cq)<<'\n';
    }
    grants.close();require(bool(grants),"grant write");
    require(ackdt.size()==total && sentdt.size()==total,"clock trace");
    std::ofstream proof(out/"proof.csv");
    proof<<"sq,send_dt,ack,ack_dt,peak_unscored\n"<<digest(commands)<<','<<digest(sentdt)<<','<<digest(order)<<','<<digest(ackdt)<<','<<peak_unscored<<'\n';
    proof.close();require(bool(proof),"proof write");
    require(window.issued==total && window.returned==total && !slots && !live && order.size()==total,"not drained");
    auto o=media.check(total);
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
