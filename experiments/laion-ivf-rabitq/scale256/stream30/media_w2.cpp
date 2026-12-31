// Replay per-release physical measurements only when HBF waves are disjoint across jobs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

using T=int64_t;
struct Job{int id=-1,stage=0;T ready=0;};
extern "C" int separated(int n,int stages,const T* ts,const int* rows,
                         const T* gpu,const T* gate,const T* span,T* done){
    constexpr T inf=std::numeric_limits<T>::max()/3;
    std::array<Job,2> jobs{};
    T now=0,cpu_end=inf,last_response=0;
    int cpu=-1,admit=0,finished=0,collisions=0;
    while(finished<n){
        if(cpu_end==now){
            Job& j=jobs[cpu];int k=rows[j.id]*stages+j.stage;
            if(span[k]>0){
                if(last_response>now)++collisions;
                last_response=std::max(last_response,now+span[k]);
            }
            j.ready=now+gate[k];
            if(++j.stage==stages){
                if(gate[k]!=0)return -1;
                done[j.id]=now;j.id=-1;++finished;
            }
            cpu=-1;cpu_end=inf;
        }
        for(auto& job:jobs)if(job.id==-1 && admit<n && ts[admit]<=now)
            job={admit++,0,now};
        if(cpu==-1){
            for(int s=0;s<2;++s)if(jobs[s].id>=0 && jobs[s].ready<=now &&
                (cpu<0 || jobs[s].id<jobs[cpu].id))cpu=s;
            if(cpu>=0)cpu_end=now+gpu[rows[jobs[cpu].id]*stages+jobs[cpu].stage];
        }
        T next=cpu_end;
        if(admit<n && (jobs[0].id<0 || jobs[1].id<0))next=std::min(next,ts[admit]);
        for(auto& job:jobs)if(job.id>=0&&job.ready>now)next=std::min(next,job.ready);
        if(finished!=n && (next<now || next==inf))return -1;
        now=next;
    }
    return collisions;
}
