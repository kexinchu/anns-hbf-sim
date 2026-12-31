// Every offered SQ entry consumes one credit until the GPU receiver admits its response.
struct Round47 {
    U n,b,price[3][2];
    U off=0,sent=0,acked=0,first=0,finish=0;
    bool overlap_done=false;
};
struct Batch47 { U first=INF, admit=0, finish=0; };
struct Task47 { U r,k; };
template<class Device> int simulate47(const char* table,const char* path,U w) {
    std::vector<Round47> a;
    std::vector<Batch47> batches;
    std::ifstream in(table);
    U count=0;
    Round47 x{};
    while(in>>x.n>>x.b>>x.price[0][0]>>x.price[0][1]>>x.price[1][0]>>x.price[1][1]>>x.price[2][0]>>x.price[2][1]){
        if(x.b==batches.size())batches.push_back(Batch47{a.size()});
        require(x.b+1==batches.size(),"bad round order");
        x.off=count;count+=x.n;a.push_back(x);
    }
    require(in.eof() && !a.empty() && w && w<=batches.size(),"table parse");
    int fd=::open(path,O_RDONLY);require(fd>=0 && fs::file_size(path)>=count*4,"short SQ");
    auto sq=(const unsigned*)mmap(nullptr,count*4,PROT_READ,MAP_PRIVATE,fd,0);
    require(sq!=MAP_FAILED,"mmap");::close(fd);
    std::vector<bool> landed(count);
    std::deque<std::pair<U,Packet>> ack;
    std::deque<Task47> gpu;
    std::deque<U> ready;
    U now=0,tail=0,rx=0,busy=0,live=0,peak=0,port=0,admitted=0,completed=0,seen=0;
    U wire_window=0,opening=0,gpu_time=0,nominal=0,start=0,end=INF,offered=0;
    U digest=14695981039346656037ull;
    auto dev=std::make_unique<Device>([&](Packet p,U ps){
        tail=std::max(tail,ps*3)+4096;
        rx+=4096;
        ack.emplace_back(tail,p);
    });
    auto rx_time=[&](){return rx-(tail>now?tail-now:0);};
    auto admit=[&](){
        auto& b=batches[admitted++];b.admit=now;gpu.push_back({b.first,0});
    };
    for(U i=0;i<w;i++)admit();
    Task47 current{};
    while(completed<batches.size()) {
        if(end==INF && !gpu.empty()){
            current=gpu.front();gpu.pop_front();
            start=now;busy=rx_time();
            end=now+a[current.r].price[current.k][0];
        }
        U hw=dev->next(),land=ack.empty()?INF:ack.front().first;
        U send=live>=20000 || ready.empty()?INF:sg3::ps_ceil(std::max(now,port))*3;
        U t=std::min({hw,land,end,send});
        require(t>=now && t!=INF,"clock failure");now=t;
        if(t==hw){dev->step();continue;}
        if(t==land){
            auto p=ack.front().second;ack.pop_front();
            auto& r=a[p.round];
            U dst=r.off+(p.id-r.first);
            require(p.id>=r.first && dst<r.off+r.sent && !landed[dst] && sq[dst]==p.encoded,"bad DMA");
            landed[dst]=true;
            digest=(digest^p.id)*1099511628211ull;digest=(digest^t)*1099511628211ull;
            ++seen;
            if(!--live)wire_window+=now-opening;
            if(++r.acked==r.n){
                r.finish=now;
                if(r.overlap_done)gpu.push_back({p.round,2});
            }
            continue;
        }
        if(t==end){
            auto [i,k]=current;auto& r=a[i];
            auto price=r.price[k];
            if(price[1]>price[0]){
                U extra=(U)(((__uint128_t)(rx_time()-busy)*(price[1]-price[0])+price[1]/2)/price[1]);
                end=start+price[0]+extra;
                require(end>=now,"HBM adjustment");
                if(end>now)continue;
            }
            gpu_time+=now-start;nominal+=price[0];end=INF;
            if(k==0){
                if(r.n)ready.push_back(i);
                gpu.push_front({i,1});
            }else if(k==1){
                r.overlap_done=true;if(r.acked==r.n)gpu.push_back({i,2});
            }else if(i+1<a.size() && a[i+1].b==r.b)gpu.push_back({i+1,0});
            else{
                batches[r.b].finish=now;++completed;
                if(admitted<batches.size())admit();
            }
            continue;
        }
        U i=ready.front();auto& r=a[i];
        if(!r.sent)r.first=offered+1;
        if(!live)opening=now;
        peak=std::max(peak,++live);
        dev->offer({++offered,i,sq[r.off+r.sent]},now/3);
        port=now+3000;
        if(++r.sent==r.n)ready.pop_front();
    }
    while(dev->next()!=INF && dev->next()<=now)dev->step();
    auto stats=dev->check(count);
    require(!live && seen==count && ack.empty() && gpu.empty() && ready.empty() && rx==4096*count && stats.any*3<=now && 16*stats.any>=stats.wire,"incomplete");
    std::cout<<"{\"wall\":"<<now<<",\"gpu\":"<<gpu_time<<",\"nominal\":"<<nominal<<",\"wire_any_ps\":"<<stats.any
             <<",\"wire_sum_ps\":"<<stats.wire<<",\"sense\":"<<stats.sense<<",\"hits\":"<<stats.hits
             <<",\"pages\":"<<count<<",\"peak_qd\":"<<peak<<",\"live_time\":"<<wire_window
             <<",\"rx\":"<<rx<<",\"ack_hash\":\""<<digest<<"\",\"batches\":[";
    for(auto& b:batches)std::cout<<(&b==&batches.front()?"":",")<<"["<<b.admit<<","<<b.finish<<"]";
    std::cout<<"]}\n";munmap((void*)sq,count*4);return 0;
}
} // namespace
int main(int argc,char** argv) {
    using namespace hbf_eventlab;
    if(argc!=5)return 1;
    return std::string(argv[4])=="full" ? simulate47<Detailed>(argv[1],argv[2],std::stoul(argv[3])) :
                                        simulate47<Calendar>(argv[1],argv[2],std::stoul(argv[3]));
}
