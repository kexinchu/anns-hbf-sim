// Each admitted B4 starts with a cold cache. Within B4 the controller survives
// all dependency barriers. External GPU time is charged by the timeline reducer.
static void group(std::ifstream &sq,std::ostream &out,U first,U offset,U count,U sink) {
    using namespace gpu_ftl;
    auto geom=sg3::geometry;
    StaticDeviceDescription desc(geom,{sg3::mocs,8,true,true},{sg3::mocs,Tick{100000000},geom.block_group_dlus()},{sg3::cores,{}});
    EventQueue events;
    auto cfg=sg3::read_config(2,false);
    DeviceDriver dev(desc,cfg,events);
    RoundRobinInterleaver mapping(GlobalByteAddress{0},geom.host_channels,geom.channel_bytes(),dlu_bytes);
    HostConfiguration hc;
    hc.hints=ReadHintMode::AllRegular;
    hc.read_burst=hc.bound_read_ids=true;
    hc.port_read_limit=sg3::ids;
    hc.max_logical_fragments=0;
    HostDriver host(dev,events,mapping,hc);
    U tail=0;
    std::deque<std::pair<U,Job>> acks;
    StaticBurstStream hbf(dev,host,[&](Job j,U ps) {
        tail=std::max(tail,ps*3)+sink;
        acks.emplace_back(tail,j);
    },{});
    sq.seekg(offset*sizeof(PageCommand));
    U total=0;
    std::vector<PageCommand> cmd;
    std::vector<char> landed;
    for(U k=0;k<count;++k) {
        U n;std::cin>>n;
        U r=first+k;
        require(n && n<=slot_pages,"invalid round");
        cmd.resize(n);
        require(bool(sq.read(reinterpret_cast<char*>(cmd.data()),n*sizeof(cmd[0]))),"truncated SQ");
        U now=sg3::ps_ceil(tail)*3, start=now, port=now, peak=0;
        auto stats=hbf.counters();
        Slot slot{};Window win{};
        require(slot.open(r+1,n),"epoch");
        landed.assign(n,0);
        while(win.returned!=n) {
            constexpr U never=UINT64_MAX;
            auto e=events.next_time();
            U hw=e?e->value*3:never;
            U ack=acks.empty()?never:acks.front().first;
            U send=win.issued<n && win.issued-win.returned<credit_limit?std::max(now,port):never;
            U next=std::min({hw,ack,send});
            require(next!=never && next>=now,"clock stalled");
            now=next;
            if(now==hw){events.run_next();continue;}
            if(now==ack) {
                auto &job=acks.front().second;
                auto j=job.id-1-total;
                auto &c=job.command;
                require(j<n && !landed[j] && c.destination%slot_pages==j,"incorrect ACK");
                Completion cq{u32(j),c.destination,c.epoch,0};
                require(cq.matches(cmd[j],j,n) && win.retire(1) && slot.acknowledge(r+1,1),"bad CQ");
                landed[j]=1;acks.pop_front();continue;
            }
            U i=win.issued;
            if(i%bell_pages==0) require(slot.publish(std::min<U>(n-i,bell_pages)),"invalid bell");
            const auto c=cmd[i];
            require(c.valid(r+1,n) && win.issue(1),"invalid SQ");
            U ps=sg3::ps_ceil(now);
            events.schedule_at(Tick{ps},EventPhase::Arrival,[&,job=Job{total+i+1,c.page(),r,ps,c}]{hbf.offer(job);});
            port=now+3000;peak=std::max<U>(peak,win.issued-win.returned);
        }
        require(acks.empty() && !events.pending() && slot.score(r+1) && slot.release(r+1),"not drained");
        auto after=hbf.counters();
        require(after[1]-stats[1]==n*21334 && after[2]+after[3]-stats[2]-stats[3]==n,"bad SG3 bytes");
        require(3*(after[0]-stats[0])<=now-start && now==tail,"interval check");
        out<<n<<' '<<now-start<<' '<<after[0]-stats[0]<<' '<<after[1]-stats[1]<<' '<<after[2]-stats[2]<<' '<<peak<<'\n';
        total+=n;
    }
    std::ostringstream audit;hbf.check(total,audit);
}
}
int main(int argc,char** argv) {
    using namespace hbf_eventlab;
    try {
        require(argc==3,"need output and sink ticks");
        U sink=std::stoull(argv[2]);
        std::ofstream out(argv[1]);out.exceptions(std::ios::badbit|std::ios::failbit);
        std::string cur,path;
        std::ifstream sq;
        U first,offset,count;
        while(std::cin>>path>>first>>offset>>count) {
            if(path!=cur) {sq.close();sq.open(path,std::ios::binary);cur=path;}
            group(sq,out,first,offset,count,sink);
        }
        return 0;
    } catch(std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
