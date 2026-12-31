template<class Dev> void diagnose(char** argv) {
    std::ifstream dt(argv[2],std::ios::binary),sq(argv[3],std::ios::binary);
    std::ifstream ack(argv[4],std::ios::binary),clock(argv[5],std::ios::binary);
    U input=0,received=0,count=0,tail=0;
    Dev dev([&](Packet p,U ps) {
        std::uint32_t o,t;
        require(bool(ack.read((char*)&o,4)) && bool(clock.read((char*)&t,4)),"read prefix");
        received+=t;tail=std::max(tail,ps*3)+4096;
        require(p.id==o+1 && tail==received,"callback divergence");
        if(count>=3577356 && count<=3577361)
            std::cout<<argv[1]<<','<<count<<','<<o<<','<<p.round+1<<','<<(p.encoded&15)<<','<<ps<<','<<tail<<'\n';
        ++count;
    });
    for(U i=0;i<3600000;i++) {
        std::uint32_t d;
        gpu_ftl::PageCommand c;
        require(bool(sq.read((char*)&c,sizeof(c))) && bool(dt.read((char*)&d,4)),"short SQ");
        input+=d;
        while(dev.next()<=input)dev.step();
        dev.offer(Packet{i+1,c.epoch-1,c.local64|(c.channel_width&15)},sg3::ps_ceil(input));
    }
    require(count>3577361,"not reached");
    std::cerr<<"validated "<<count<<" original completions before input #3600000\n";
}
}
int main(int argc,char** argv) {
    if(argc!=6)return 2;
    using namespace hbf_eventlab;
    try {
        if(std::string(argv[1])=="calendar")diagnose<Calendar>(argv);
        else diagnose<Detailed>(argv);
    }catch(std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
