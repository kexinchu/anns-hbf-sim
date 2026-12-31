// Counterfactual: at batch admission all page addresses are known, and GPU work
// can run concurrently. The caller must wait for both before retiring the slot.
#include "cube.cpp"

struct SpecJob {
    int id=-1, row=-1, left=0;
    I next=0, limit=0;
    bool gpu_started=false, gpu_done=false;
};

extern "C" int cube_oracle(Data* d, int n, int w, const I* arrivals, const int32_t* rows,
                           I trim, I* done, double* stats) {
    if (d->nw!=1) return 1;
    std::vector<SpecJob> jobs(w);
    std::array<I,Slots> units{};
    std::array<I,Channels> links{};
    std::priority_queue<E> events;
    int head=0, completed=0, cpu=-1, fast=-1, outstanding=0, round=0;
    I now=0,cpu_end=Inf,fast_end=Inf;
    double reads=0, gpu_ticks=0, media_ticks=0, overlap_ticks=0;
    while(completed<n){
        if(cpu_end==now){
            jobs[cpu].gpu_done=true;
            cpu=-1; cpu_end=Inf;
        }
        if(fast_end==now){
            auto& j=jobs[fast]; if(now>trim)reads+=j.left;
            j.left=0;fast=-1;fast_end=Inf;
        }
        while(!events.empty() && events.top().end==now){
            E e=events.top();events.pop();
            if(e.kind==0){
                links[e.ch]=std::max(now,links[e.ch])+Tx;
                events.push({links[e.ch],1,e.ch,e.job});
            }else{
                --outstanding;--jobs[e.job].left;
                if(now>trim)++reads;
            }
        }
        for(auto& j:jobs)if(j.id>=0 && j.gpu_done && j.left==0){
            done[j.id]=now;j=SpecJob{};++completed;
        }
        if(completed==n)break;
        bool vacant=false;
        for(auto& j:jobs)if(j.id<0){
            if(head<n && arrivals[head]<=now){
                j.id=head;j.row=rows[head++];
                j.next=d->off[2*j.row];j.limit=d->off[2*j.row+1];
                j.left=int(j.limit-j.next);
            }else vacant=true;
        }
        if(cpu<0){
            for(int s=0;s<w;++s){
                auto& j=jobs[s];
                if(j.id>=0&&!j.gpu_started&&(cpu<0||j.id<jobs[cpu].id))cpu=s;
            }
            if(cpu>=0){
                auto& j=jobs[cpu];j.gpu_started=true;
                cpu_end=now+d->cpu[2*j.row]+d->cpu[2*j.row+1];
            }
        }
        I next_arr=vacant && head<n ? arrivals[head]:Inf;
        if(fast<0&&events.empty()){
            int unissued=0,s=-1;
            for(int k=0;k<w;++k)if(jobs[k].next<jobs[k].limit){++unissued;s=k;}
            if(unissued==1 && d->isolated[jobs[s].row].pages==jobs[s].left){
                I until=now+d->isolated[jobs[s].row].time;
                // Only admissions expose pages. When all slots are occupied and
                // only one has pending media, another retires no earlier than
                // the active GPU stage ends. The media owner retires at/after until.
                I reveal=vacant?next_arr:cpu_end;
                if(reveal>until&&!(now<trim&&until>=trim)){
                    jobs[s].next=jobs[s].limit;fast=s;fast_end=until;
                }
            }
        }
        if(fast<0){
            while(outstanding<Depth){
                int s=-1;
                for(int k=0;k<w;++k){int ix=(round+k)%w;if(jobs[ix].next<jobs[ix].limit){s=ix;break;}}
                if(s<0)break;
                int page=d->addr[jobs[s].next++],ch=page%Channels,unit=page%Slots;
                units[unit]=std::max(now,units[unit])+Sense;
                events.push({units[unit],0,ch,s});++outstanding;round=(s+1)%w;
            }
        }
        I next=std::min({next_arr,cpu_end,fast_end,events.empty()?Inf:events.top().end});
        if(next==Inf||next<now)return 2;
        I dt=std::max<I>(0,next-std::max(now,trim));
        bool media=fast>=0||outstanding>0;
        if(cpu>=0)gpu_ticks+=dt;
        if(media)media_ticks+=dt;
        if(cpu>=0&&media)overlap_ticks+=dt;
        now=next;
    }
    stats[0]=reads;stats[1]=gpu_ticks;stats[2]=media_ticks;stats[3]=overlap_ticks;
    return 0;
}
