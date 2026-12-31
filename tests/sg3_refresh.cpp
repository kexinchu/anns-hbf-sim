#include "sg3_refresh.hpp"
#include "sg3_limits.hpp"
#include <cstdlib>
#include <iostream>

using namespace sg3;
namespace fs=std::filesystem;

static void verify(bool ok) {
    if(!ok)throw std::runtime_error("refresh contract violation");
}
static fs::path plan(fs::path path, unsigned key, unsigned target) {
    std::ofstream out(path);
    for(int i=1;i<=32;++i)out<<i<<" 0 0\n";
    out<<"1\n1 "<<key<<" "<<target<<"\n";
    return path;
}
int main() {
    try {
        auto tmp=fs::temp_directory_path()/"sg3-refresh-XXXXXX";
        auto src=tmp.string();
        if(!mkdtemp(src.data()))throw std::runtime_error("temporary directory");
        fs::path root=src;
        EventQueue q;
        const unsigned slot=2040*256+3;
        for(auto [key,dst]: {std::pair{3u,slot+256},std::pair{3u,slot+1},
                             std::pair{100003u,slot},std::pair{3u,3u}}) {
            bool bad=false;
            try {Refresh r("batch8",plan(root/"bad",key,dst),q,2000000);}
            catch(const std::invalid_argument&) {bad=true;}
            verify(bad);
        }
        auto bad=plan(root/"signed",3,slot);
        {
            std::ifstream in(bad);
            std::string text((std::istreambuf_iterator<char>(in)),{});
            std::ofstream out(bad);
            out<<"-18446744073709551615"<<text.substr(1);
        }
        bool invalid=false;
        try {Refresh r("batch8",bad,q,2000000);}
        catch(const std::invalid_argument&){invalid=true;}
        verify(invalid);
        auto path=plan(root/"plan",3,slot);
        for(std::string mode:{"batch8","slice8","auto8","slice1"}) {
            EventQueue ev;
            Refresh r(mode,path,ev,2000000);
            auto dir=root/mode;
            fs::create_directory(dir);
            U accesses=0,available=0;
            r.bind([&](BankKey b){
                verify(b.channel==3 && !b.die && b.bank%4==0);
                ++accesses;
                available=std::max(available,ev.now().value)+32000;
                return Tick{available+2000};
            },[](unsigned ch){verify(ch==3);},dir);
            std::vector<gpu_ftl::PageCommand> a;
            for(unsigned row=0;row<2048;++row)a.push_back(gpu_ftl::encode(row*256+3,row,1));
            auto b=a;
            r.snapshot(a,0,a.size(),1,0);
            r.handoff(3);
            r.launch(1,3);
            ev.run();
            verify(r.stopped(3) && !accesses);
            r.delivered(3);
            ev.run();
            verify(accesses==4096 && !r.stopped(3));
            // The old snapshot remains pinned. New requests observe the copy.
            r.snapshot(b,0,b.size(),2,ev.now().value*3);
            for(unsigned i=0;i<2048;++i) {
                verify(a[i].page()==256*i+3 && b[i].page()==2040*65536+256*i+3);
                r.acknowledge(a[i].page(),b[i].page(),ev.now().value*3);
            }
            bool stale=false;
            try {r.acknowledge(3,b[1].page(),ev.now().value*3);}
            catch(const std::invalid_argument&){stale=true;}
            verify(stale);
            U commit=ev.now().value;
            for(auto& cmd:a)r.acknowledge(cmd.page(),cmd.page(),commit*3);
            r.drain();
            verify(ev.now().value==commit+(mode=="slice1"?8ull:1ull)*1000000000);
        }
        Bursts w;
        w.add(10);w.add(3000010);w.add(30000010);
        verify(w.us==1 && w.ten_us==2);
        fs::remove_all(root);
        std::cout<<"Passed SG3 refresh checks\n";
    } catch(const std::exception& ex) {
        std::cerr<<ex.what()<<'\n';
        return 1;
    }
}
