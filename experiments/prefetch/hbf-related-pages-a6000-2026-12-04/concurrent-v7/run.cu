#define main old_main
#include "base_main.cu"
#undef main
#include <random>
#include <sstream>
#include "concurrent.cuh"
int main(int argc,char**argv){try{
 CK(cudaSetDevice(0));int mode=argc>1?atoi(argv[1]):0;bool baseline=argc>2&&string(argv[2])=="base";
 Dev a=setup();cudaFree(a.centers);a.centers=nullptr;cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*h;CK(cudaMallocHost(&h,sizeof(State)));K*ans;CK(cudaMallocHost(&ans,128*8));auto gt=load<U>("gt.u32",1760);
 IO io{alloc<U>(NBANK*BLOCKS),alloc<U>(NBANK*BLOCKS),alloc<U>(MAXP),alloc<unsigned long long>(MAXP),alloc<unsigned long long>(1),alloc<unsigned long long>(64)};
 vector<Enrich*>en;vector<NextRound*>meta;vector<Graph*>initial;
 for(int k=0;k<=4;k++){auto*e=new Enrich(a,k);en.push_back(e);initial.push_back(new Graph([&]{e->emit(st);},st));meta.push_back(new NextRound(a,e,st));}
 map<tuple<int,int,int>,FullPayload*>payload;
 for(int tile:{0,512,1024})for(int cap=tile?tile:16;cap<=(tile?20480:32768);cap=tile?cap+tile:cap*2)for(int p=0;p<2;p++)payload[{tile,cap,p}]=new FullPayload(a,cap,tile,mode,p,io,st,rs);
 vector<pair<int,int>>configs;for(int k=0;k<=(baseline?0:4);k++)for(int tile:{0,512,1024})configs.push_back({k,tile});
 vector<int>queries;for(int q=80;q<88;q++)queries.push_back(q);for(int q=112;q<144;q++)queries.push_back(q);
 if(argc>3&&string(argv[3])=="smoke")queries={80,86};
 ofstream out("runs.jsonl"),tr("traces.jsonl");out<<setprecision(10);tr<<setprecision(10);int epoch=0;
 auto run=[&](int qi,int k,int tile,int rep,bool pro,bool save){State init{};init.beam=128;init.width=64;init.extra=k;init.qi=qi;init.epoch=++epoch;int rounds=0,expansions=0,total_demand=0,maxwave=0,host_syncs=0;double dist=0,compute=0;vector<string>saved;
 auto start=Clock::now();init_query<<<1,256,0,st>>>(a,init);initial[k]->launch(st);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));host_syncs++;
 for(int it=0;it<2048&&!h->done;it++){
  if(h->error||h->ncache+h->npage>CACHEP)throw runtime_error("state/capacity");int n=h->npage;
  if(n){rounds++;expansions+=h->nchosen;total_demand+=h->ndemand;maxwave=max(maxwave,n);int cap=tile?((n+tile-1)/tile)*tile:16;if(!tile)while(cap<n)cap*=2;
   auto*p=payload.at({tile,cap,int(pro)});p->launch(st);
   if(pro){CK(cudaStreamSynchronize(st));vector<U>pages(n),chosen(h->nchosen);CK(cudaMemcpy(pages.data(),a.pages,n*4,cudaMemcpyDeviceToHost));if(chosen.size())CK(cudaMemcpy(chosen.data(),a.chosen,chosen.size()*4,cudaMemcpyDeviceToHost));vector<unsigned long long>dead(n),observed((n+p->tile-1)/p->tile);
    if(mode){CK(cudaMemcpy(dead.data(),io.deadlines,n*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(observed.data(),io.observed,observed.size()*8,cudaMemcpyDeviceToHost));}
    std::ostringstream ss;ss<<setprecision(10)<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"tile\":"<<tile<<",\"mode\":"<<mode<<",\"round\":"<<rounds<<",\"ndemand\":"<<h->ndemand<<",\"chosen\":[";
    for(int j=0;j<chosen.size();j++)ss<<(j?",":"")<<chosen[j];ss<<"],\"pages\":[";for(int j=0;j<n;j++)ss<<(j?",":"")<<pages[j];ss<<"]";
    if(mode){ss<<",\"deadlines_ns\":[";for(int j=0;j<n;j++)ss<<(j?",":"")<<dead[j];ss<<"],\"observed_ns\":[";for(int j=0;j<observed.size();j++)ss<<(j?",":"")<<observed[j];ss<<"]";}
    ss<<",\"parts\":[";for(int j=0;j<observed.size();j++){double d=dtime(p->ds[j],p->de[j]),c=dtime(p->cs[j],p->ce[j]);dist+=d;compute+=c;ss<<(j?",":"")<<"{\"n\":"<<min(p->tile,n-j*p->tile)<<",\"distance_us\":"<<d<<",\"compute_us\":"<<c<<"}";}ss<<"]}\n";saved.push_back(ss.str());
   }
  }
  meta[k]->launch(st);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));host_syncs++;
 }
 if(!h->done)throw runtime_error("round limit");CK(cudaMemcpyAsync(ans,a.front,128*8,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));host_syncs++;double us=elapsed(start);
 if(!save)return;int hits=0;for(int i=0;i<10;i++)for(int j=0;j<10;j++)hits+=(U(~ans[i])==gt[qi*10+j]);
 out<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"tile\":"<<tile<<",\"mode\":"<<mode<<",\"rep\":"<<rep<<",\"profile\":"<<int(pro)<<",\"wall_us\":"<<us<<",\"recall\":"<<hits/10.<<",\"pages\":"<<h->ncache<<",\"demand_pages\":"<<total_demand<<",\"rounds\":"<<rounds<<",\"steps\":"<<h->round<<",\"expanded\":"<<expansions<<",\"max_wave_pages\":"<<maxwave<<",\"host_syncs\":"<<host_syncs<<",\"distance_us\":"<<dist<<",\"compute_us\":"<<compute<<",\"ids\":[";for(int j=0;j<10;j++)out<<(j?",":"")<<U(~ans[j]);out<<"]}\n";for(auto&line:saved)tr<<line;
 };
 for(auto[k,t]:configs)for(int w=0;w<3;w++)run(queries[0],k,t,-1,false,false);
 mt19937 rng(71204);
 for(int rep=0;rep<5;rep++){for(int q:queries){shuffle(configs.begin(),configs.end(),rng);for(auto[k,t]:configs)run(q,k,t,rep,false,true);}out.flush();cout<<"TIMED "<<rep<<endl;}
 for(int q:queries){shuffle(configs.begin(),configs.end(),rng);for(auto[k,t]:configs)run(q,k,t,5,true,true);out.flush();tr.flush();cout<<"PROFILE "<<q<<endl;}
 }catch(exception&e){cerr<<e.what()<<endl;return 2;}return 0;}
