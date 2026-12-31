// T057 audit clock: the T053 binary-heap media clock receives only the GPU
// publication / scoring / release times. Group caps and dependencies are
// reconstructed here, independently of E021's service scheduler.
#include "../../E020_return-path/verification/media.hpp"
extern "C" void inspect(int nb,int ng,int grain,int capacity,
    const int* ends,const int* page,const unsigned char* width,const int* refs,
    int ne,const Tick* events,Tick* obs,Tick* stat) {
    RefClock io(page,width);
    std::vector<int> label(ends[nb]),batch,seen(nb),nack(ng);
    int ngroups=0;
    for(int b=0;b<nb;b++){
        for(int start=ends[b];start<ends[b+1];start+=grain){
            int stop=std::min(ends[b+1],start+grain);
            std::fill(label.begin()+start,label.begin()+stop,ngroups++);
            batch.push_back(b);
        }
    }
    assert(ngroups==ng);
    int promised=0,end=0,sent=0,occupied=0,done=0;
    Tick before=0;
    auto blocked=[&](){return sent<end && label[sent]==promised && occupied+grain>capacity;};
    auto step=[&](Tick now,int active){
        Tick span=now-before;
        assert(span>=0 && active<=QD);
        stat[0]+=span;
        if(active)stat[1]+=span;
        stat[active==QD?4:blocked()?2:3]+=span;
        stat[5]+=span*active;
        before=now;
    };
    auto submit=[&](Tick now){
        while(sent<end&&!blocked()&&io.live<QD){
            if(label[sent]==promised){
                obs[promised*8]=now;promised++;occupied+=grain;
                assert(occupied<=capacity);
            }
            io.issue(now,sent++);
        }
        stat[6]=std::max<Tick>(stat[6],occupied);
        stat[7]=std::max<Tick>(stat[7],io.live);
    };
    for(int i=0;i<ne;i++){
        Tick t=events[3*i],kind=events[3*i+1];
        int group=events[3*i+2],b=batch[group];
        while(io.next()<=t){
            Tick now=io.next();
            int id=io.event();
            if(id<0)continue;
            step(now,io.live+1);
            int g=label[id];
            ++seen[batch[g]];++nack[g];++done;
            obs[g*8+1]=now;
            obs[g*8+5]+=refs[id];
            submit(now);
        }
        step(t,io.live);
        Tick* x=obs+8*group;
        if(kind==0){
            assert(end==ends[b]);
            end=ends[b+1];submit(t);
        }else if(kind==3){
            assert(nack[group]==std::min(grain,ends[b+1]-ends[b]-int(events[3*i+2]-label[ends[b]])*grain));
            x[2]=seen[b];x[3]=occupied;x[4]=io.live;
            occupied-=grain;assert(occupied>=0);
            submit(t);
        }else{
            assert(kind==1||kind==2);
            x[5+kind]=io.writes(t);
        }
    }
    assert(io.live==0&&io.next()==NEVER&&io.bytes==io.writes(before));
    assert(occupied==0&&sent==done&&sent==ends[nb]&&promised==ngroups);
    stat[8]=done;stat[9]=io.bytes;
}
