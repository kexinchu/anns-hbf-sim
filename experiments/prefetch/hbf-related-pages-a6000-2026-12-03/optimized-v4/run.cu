#define main original_entry
#include "base_main.cu"
#undef main
#include <random>
struct FastPayload {
 Graph*g; vector<cudaEvent_t> ready,done;cudaEvent_t fork;
 FastPayload(Dev a,int cap,int chunk,cudaStream_t st,cudaStream_t rs){int tile=chunk?chunk:cap,count=(cap+tile-1)/tile;
 if(chunk){ready.resize(count);done.resize(count);for(auto*v:{&ready,&done})for(auto&e:*v)CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));CK(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));}
 g=new Graph([&]{if(chunk){CK(cudaEventRecord(fork,st));CK(cudaStreamWaitEvent(rs,fork));}for(int j=0;j<count;j++){auto r=chunk?rs:st;if(chunk&&j>=2)CK(cudaStreamWaitEvent(r,done[j-2]));gather<<<tile,256,0,r>>>(a,j*tile,tile);if(chunk){CK(cudaEventRecord(ready[j],r));CK(cudaStreamWaitEvent(st,ready[j]));}score_pages<<<max(4,(tile*3*32+127)/128),128,0,st>>>(a,j*tile,tile);merge_front<<<1,128,0,st>>>(a,j*tile,tile);if(chunk)CK(cudaEventRecord(done[j],st));}advance<<<1,1,0,st>>>(a);},st);
 }
 void launch(cudaStream_t st){g->launch(st);}
};
struct Meta {
 cudaGraph_t g;cudaGraphExec_t e;
 Meta(Dev a,K*scratch,int version,bool related,cudaStream_t st){
 a.terminal_guard=version==3; CK(cudaGraphCreate(&g,0));if(version==2)CK(cudaGraphConditionalHandleCreate(&a.gate,g,0,0));
 auto body=[&]{demand<<<32,128,0,st>>>(a);if(related){vote<<<1024,128,0,st>>>(a);vote_keys<<<1024,128,0,st>>>(a);if(version){shard_pages<<<8,128,0,st>>>(a,scratch);merge_shards<<<1,128,0,st>>>(a,scratch);}else select_pages<<<1,128,0,st>>>(a);centroid_keys<<<64,128,0,st>>>(a);select_centroid<<<1,128,0,st>>>(a);append_pages<<<1,256,0,st>>>(a);}else set_demand<<<1,1,0,st>>>(a);};
 CK(cudaStreamBeginCaptureToGraph(st,g,nullptr,nullptr,0,cudaStreamCaptureModeGlobal));prepare<<<1,256,0,st>>>(a);if(version!=2)body();cudaGraph_t captured;CK(cudaStreamEndCapture(st,&captured));
 if(version==2){cudaGraphNode_t dep;size_t count=1;CK(cudaGraphGetNodes(g,&dep,&count));if(count!=1)throw runtime_error("prepare graph nodes");cudaGraphNodeParams p{};p.type=cudaGraphNodeTypeConditional;p.conditional.handle=a.gate;p.conditional.type=cudaGraphCondTypeIf;p.conditional.size=1;cudaGraphNode_t node;CK(cudaGraphAddNode(&node,g,&dep,1,&p));auto inner=p.conditional.phGraph_out[0];CK(cudaStreamBeginCaptureToGraph(st,inner,nullptr,nullptr,0,cudaStreamCaptureModeGlobal));body();CK(cudaStreamEndCapture(st,&captured));}
 CK(cudaGraphInstantiate(&e,g,0,0,0));CK(cudaGraphUpload(e,st));CK(cudaStreamSynchronize(st));
 }
 void launch(cudaStream_t st){CK(cudaGraphLaunch(e,st));}
};
struct Conf{int tile,related,version;Meta*meta;};
int main(int argc,char**argv){try{
 CK(cudaSetDevice(0));Dev a=setup();K*scratch=alloc<K>(2048);cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*h;CK(cudaMallocHost(&h,sizeof(State)));K*answer;CK(cudaMallocHost(&answer,128*8));auto gt=load<U>("gt.u32",1760);int epoch=0;
 map<pair<int,int>,FastPayload*>fast;map<pair<int,int>,Payload*>profile;
 for(int tile:{0,512,1024})for(int cap=tile?tile:16;cap<=8192;cap=tile?cap+tile:cap*2){fast[{tile,cap}]=new FastPayload(a,cap,tile,st,rs);profile[{tile,cap}]=new Payload(a,cap,tile,st,rs);}
 vector<Conf>cs;for(int tile:{0,512,1024})for(int related:{0,1})for(int version:{0,1,2,3})if(related||version!=1)cs.push_back({tile,related,version,new Meta(a,scratch,version,related,st)});
 ofstream out("runs.jsonl"),tr("traces.jsonl");out<<setprecision(9);tr<<setprecision(9);int q0=argc>1?atoi(argv[1]):80,q1=argc>2?atoi(argv[2]):176;vector<int>ix(cs.size());for(int i=0;i<ix.size();i++)ix[i]=i;mt19937 rng(41203);
 auto run=[&](Conf&c,int qi,int rep,bool prof,bool save){State init{};init.beam=128;init.width=64;init.extra=c.related?16:0;init.rule=c.related?3:0;init.qi=qi;init.epoch=++epoch;int nround=0;vector<Round>rr;
 auto start=Clock::now();init_query<<<1,256,0,st>>>(a,init);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));
 for(int it=0;it<2048&&!h->done;it++){if(h->error||h->ncache+h->npage>CACHEP)throw runtime_error("state capacity/error");int n=h->npage;if(n){nround++;int cap=c.tile?((n+c.tile-1)/c.tile)*c.tile:16;if(!c.tile)while(cap<n)cap*=2;
 if(prof){Round r{};r.n=n;r.nd=h->ndemand;auto pp=profile.at({c.tile,cap});pp->launch(st);CK(cudaStreamSynchronize(st));r.parts=pp->parts(n);r.pages.resize(n);CK(cudaMemcpy(r.pages.data(),a.pages,n*4,cudaMemcpyDeviceToHost));rr.push_back(move(r));}else fast.at({c.tile,cap})->launch(st);}
 c.meta->launch(st);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));}
 if(!h->done)throw runtime_error("iteration cap");CK(cudaMemcpyAsync(answer,a.front,128*8,cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));double us=elapsed(start);int hits=0;for(int i=0;i<10;i++)for(int j=0;j<10;j++)hits+=(U(~answer[i])==gt[qi*10+j]);if(!save)return;
 auto&o=prof?tr:out;o<<"{\"tile\":"<<c.tile<<",\"related\":"<<c.related<<",\"version\":"<<c.version<<",\"query\":"<<qi<<",\"rep\":"<<rep<<",\"wall_us\":"<<us<<",\"pages\":"<<h->ncache<<",\"nround\":"<<nround<<",\"steps\":"<<h->round<<",\"recall\":"<<hits/10.<<",\"ids\":[";for(int j=0;j<10;j++)o<<(j?",":"")<<U(~answer[j]);o<<"]";
 if(prof){o<<",\"rounds\":[";for(int j=0;j<rr.size();j++){auto&r=rr[j];o<<(j?",":"")<<"{\"n\":"<<r.n<<",\"nd\":"<<r.nd<<",\"pages\":[";for(int k=0;k<r.pages.size();k++)o<<(k?",":"")<<r.pages[k];o<<"],\"parts\":[";for(int k=0;k<r.parts.size();k++){auto&p=r.parts[k];o<<(k?",":"")<<"{\"n\":"<<p.n<<",\"gather_us\":"<<p.gather<<",\"compute_us\":"<<p.compute<<"}";}o<<"]}";}o<<"]";}o<<"}\n";
 };
 // Warm every graph family before timing. Interleave family order and repeat sweeps.
 for(auto&c:cs)for(int w=0;w<3;w++)run(c,q0,-1,false,false);
 for(int rep=0;rep<9;rep++){for(int qi=q0;qi<q1;qi++){shuffle(ix.begin(),ix.end(),rng);for(int i:ix)run(cs[i],qi,rep,false,true);}out.flush();cout<<"TIMING REP "<<rep<<endl;}
 // Profiling is a distinct pass; no external timing events or trace copies in timed runs.
 for(int rep=0;rep<3;rep++)for(int qi=q0;qi<q1;qi++){shuffle(ix.begin(),ix.end(),rng);for(int i:ix)run(cs[i],qi,rep,true,true);tr.flush();cout<<"TRACE "<<rep<<" "<<qi<<endl;}
 }catch(exception&e){cerr<<e.what()<<endl;return 2;}return 0;}
