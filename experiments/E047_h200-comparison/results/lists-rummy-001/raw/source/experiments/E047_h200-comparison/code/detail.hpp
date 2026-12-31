// Reference backend: directly run the E046 instrumented E039 EventLab controller.
struct Detailed {
    Geometry geom=sg3::geometry;
    StaticDeviceDescription desc{geom,{sg3::mocs,8,true,true},{sg3::mocs,Tick{100000000},geom.block_group_dlus()},{sg3::cores,{}}};
    EventQueue events;
    ExecutionConfiguration cfg=sg3::read_config(2,false);
    DeviceDriver dev{desc,cfg,events};
    RoundRobinInterleaver mapping{GlobalByteAddress{0},geom.host_channels,geom.channel_bytes(),dlu_bytes};
    static HostConfiguration config() {
        HostConfiguration h;h.hints=ReadHintMode::AllRegular;
        h.read_burst=h.bound_read_ids=true;h.port_read_limit=sg3::ids;h.max_logical_fragments=0;return h;
    }
    HostDriver host{dev,events,mapping,config()};
    StaticBurstStream hbf;
    explicit Detailed(Callback cb):hbf(dev,host,[cb](Job j,U ps){
        cb(Packet{j.id,j.group,j.command.local64|(j.command.channel_width&15)},ps);
    },{}) {}
    void offer(Packet p,U ps) {
        auto cmd=gpu_ftl::PageCommand{p.encoded&~63u,0,64|(p.encoded&15),unsigned(p.round+1)};
        events.schedule_at(Tick{ps},EventPhase::Arrival,[this,j=Job{p.id,cmd.page(),p.round,ps,cmd}]{hbf.offer(j);});
    }
    U next(){auto t=events.next_time();return t?t->value*3:INF;}
    void step(){events.run_next();}
    Observer check(U n) {
        std::ostringstream out;hbf.check(n,out);
        auto a=hbf.counters();
        return {a[0],a[1],0,0,a[2],a[3],n};
    }
};
