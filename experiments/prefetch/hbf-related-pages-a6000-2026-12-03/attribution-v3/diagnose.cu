#define main original_entry
#include "base_main.cu"
#undef main
struct Timed {
 vector<cudaEvent_t> b,e; vector<string> names; Graph*g;
 Timed(vector<pair<string,function<void()>>> fs,cudaStream_t st){
 for(auto &f:fs){names.push_back(f.first);cudaEvent_t x,y;CK(cudaEventCreate(&x));CK(cudaEventCreate(&y));b.push_back(x);e.push_back(y);}
 g=new Graph([&]{for(int i=0;i<fs.size();i++){CK(cudaEventRecordWithFlags(b[i],st,cudaEventRecordExternal));fs[i].second();CK(cudaEventRecordWithFlags(e[i],st,cudaEventRecordExternal));}},st);
 }
 void launch(cudaStream_t st){g->launch(st);}void json(ostream&o){o<<"{";for(int i=0;i<b.size();i++)o<<(i?",":"")<<'"'<<names[i]<<"\":"<<dtime(b[i],e[i]);o<<"}";}
};
template<class T>vector<T>readgpu(T*p,int n){vector<T>v(n);if(n)CK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
template<class T>void arr(ostream&o,const vector<T>&v){o<<'[';for(int i=0;i<v.size();i++)o<<(i?",":"")<<v[i];o<<']';}
vector<U> ids(vector<K> v){vector<U>out;for(K k:v)if(k)out.push_back(U(~k));return out;}
double probe(function<void()> f,cudaStream_t st){Graph g(f,st);cudaEvent_t b,e;CK(cudaEventCreate(&b));CK(cudaEventCreate(&e));g.launch(st);CK(cudaStreamSynchronize(st));vector<double>t;for(int r=0;r<7;r++){CK(cudaEventRecord(b,st));for(int j=0;j<10;j++)g.launch(st);CK(cudaEventRecord(e,st));CK(cudaEventSynchronize(e));t.push_back(dtime(b,e)/10);}sort(t.begin(),t.end());cudaEventDestroy(b);cudaEventDestroy(e);return t[3];}
int main(int argc,char**argv){try{
 CK(cudaSetDevice(0));Dev a=setup();Dev ca=a;ca.vkeys=alloc<K>(256);auto scratch=alloc<K>(MAXP*3+512),shadow=alloc<K>(512),shards=alloc<K>(8*256),shout=alloc<K>(256);
 cudaStream_t st,rs;CK(cudaStreamCreate(&st));CK(cudaStreamCreate(&rs));State*h;CK(cudaMallocHost(&h,sizeof(State)));auto gt=load<U>("gt.u32",1760);int epoch=0;
 map<int,Timed*> payload;map<int,Payload*>fastpayload;
 for(int c=16;c<=16384;c*=2){payload[c]=new Timed({{"gather",[=]{gather<<<c,256,0,st>>>(a,0,c);}}, {"distance",[=]{score_pages<<<max(4,(c*3*32+127)/128),128,0,st>>>(a,0,c);}}, {"frontier",[=]{merge_front<<<1,128,0,st>>>(a,0,c);}}},st);fastpayload[c]=new Payload(a,c,0,st,rs);}
 ofstream out("phases.jsonl"),abl("ablation.jsonl");out<<setprecision(9);abl<<setprecision(9);
 int q0=argc>1?atoi(argv[1]):112,q1=argc>2?atoi(argv[2]):176;
 for(int rule:{0,1,2,3}){
 vector<pair<string,function<void()>>> fs={{"prepare",[=]{prepare<<<1,256,0,st>>>(a);}}, {"demand",[=]{demand<<<32,128,0,st>>>(a);}}};
 if(rule){fs.push_back({"vote",[=]{vote<<<1024,128,0,st>>>(a);}});fs.push_back({"vote_keys",[=]{vote_keys<<<1024,128,0,st>>>(a);}});fs.push_back({"vote_select",[=]{select_pages<<<1,128,0,st>>>(a);}});if(rule==3){fs.push_back({"centroid_distance",[=]{centroid_keys<<<64,128,0,st>>>(ca);}});fs.push_back({"centroid_select",[=]{select_centroid<<<1,128,0,st>>>(ca);}});}fs.push_back({"append",[=]{append_pages<<<1,256,0,st>>>(a);}});}else fs.push_back({"append",[=]{set_demand<<<1,1,0,st>>>(a);}});
 Timed meta(fs,st);Graph fastmeta([&]{for(auto &f:fs)f.second();},st);
 for(int qi=q0;qi<q1;qi++){
 vector<pair<int,U>> actions;vector<U>original;int normalrounds=0;
 auto run=[&](int rep,int skipstep,U skippage,bool detail){State ini{};ini.beam=128;ini.width=64;ini.extra=rule?16:0;ini.rule=rule;ini.qi=qi;ini.epoch=++epoch;ini.skip_round=skipstep;ini.skip_page=skippage;
 init_query<<<1,256,0,st>>>(a,ini);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));int rounds=0,pages=0;auto start=Clock::now();
 for(int it=0;it<2048&&!h->done;it++){
 if(h->error||h->npage>MAXP||h->ncache+h->npage>CACHEP)throw runtime_error("capacity/error");int n=h->npage,nd=h->ndemand,step=h->round;int cap=16;while(cap<n)cap*=2;
 if(detail){out<<"{\"kind\":\"round\",\"rule\":"<<rule<<",\"qi\":"<<qi<<",\"rep\":"<<rep<<",\"step\":"<<step<<",\"n\":"<<n<<",\"nd\":"<<nd<<",\"nvote\":"<<h->nvote;
 if(rep==0){auto ps=readgpu(a.pages,n);out<<",\"pages\":";arr(out,ps);out<<",\"chosen\":";arr(out,readgpu(a.chosen,step?h->nchosen:0));if(rule==3){if(n>nd)actions.push_back({step,0xffffffffu});for(int j=nd;j<n;j++)actions.push_back({step,ps[j]});}}
 if(step){out<<",\"meta_us\":";meta.json(out);} }
 if(n){rounds++;pages+=n;if(!detail)fastpayload.at(cap)->launch(st);else{
 payload.at(cap)->launch(st);CK(cudaStreamSynchronize(st));out<<",\"payload_us\":";payload.at(cap)->json(out);
 if(rep==0){out<<",\"front\":";arr(out,ids(readgpu(a.front,128)));
 // Keys still contain the identical pre-merge frontier followed by all new scores.
 micro_select<<<1,128,0,st>>>(a.keys,128+3*nd,shadow,128);CK(cudaStreamSynchronize(st));out<<",\"demand_front\":";arr(out,ids(readgpu(shadow,128)));
 if(rule&&n>nd){Dev pa=a;pa.keys=scratch;out<<",\"probe_us\":{";
 out<<"\"distance_demand\":"<<probe([=]{score_pages<<<max(4,(nd*3*32+127)/128),128,0,st>>>(pa,0,nd);},st);
 out<<",\"distance_full\":"<<probe([=]{score_pages<<<max(4,(n*3*32+127)/128),128,0,st>>>(pa,0,n);},st);
 out<<",\"distance_extra\":"<<probe([=]{extra_scores<<<max(1,((n-nd)*3*32+127)/128),128,0,st>>>(a,nd,n-nd,scratch);},st);
 out<<",\"frontier_demand\":"<<probe([=]{micro_select<<<1,128,0,st>>>(a.keys,128+3*nd,shadow,128);},st);
 out<<",\"frontier_full\":"<<probe([=]{micro_select<<<1,128,0,st>>>(a.keys,128+3*n,shadow,128);},st);
 if(rule==3&&h->nvote){auto expected=readgpu(a.pkeys,16); // Current pkeys is centroid result, so validate graph top256 independently.
 select_pages<<<1,128,0,st>>>(a);CK(cudaStreamSynchronize(st));auto exact=readgpu(a.pkeys,256);
 out<<",\"vote_select_one\":"<<probe([=]{select_pages<<<1,128,0,st>>>(a);},st);
 out<<",\"vote_select_shard8\":"<<probe([=]{shard_pages<<<8,128,0,st>>>(a,shards);micro_select<<<1,128,0,st>>>(shards,2048,shout,256);},st);auto actual=readgpu(shout,256);if(actual!=exact)throw runtime_error("shard mismatch");
 CK(cudaMemcpy(a.pkeys,expected.data(),16*8,cudaMemcpyHostToDevice));}
 out<<"}";}}
 advance<<<1,1,0,st>>>(a);
 }}
 if(detail)out<<"}\n";
 if(detail)meta.launch(st);else fastmeta.launch(st);CK(cudaMemcpyAsync(h,a.s,sizeof(State),cudaMemcpyDeviceToHost,st));CK(cudaStreamSynchronize(st));
 }
 if(!h->done)throw runtime_error("termination");double wall=elapsed(start);auto final=ids(readgpu(a.front,10));int hits=0;for(U v:final)for(int j=0;j<10;j++)hits+=(v==gt[qi*10+j]);auto&o=detail?out:abl;
 o<<"{\"kind\":\"query\",\"rule\":"<<rule<<",\"qi\":"<<qi<<",\"rep\":"<<rep<<",\"skipstep\":"<<skipstep<<",\"skippage\":"<<skippage<<",\"rounds\":"<<rounds<<",\"steps\":"<<h->round<<",\"pages\":"<<pages<<",\"hits\":"<<hits<<",\"wall_us_instrumented\":"<<wall<<",\"ids\":";arr(o,final);if(detail){o<<",\"terminal_meta_us\":";meta.json(o);}o<<"}\n";
 if(detail&&rep==0){original=final;normalrounds=rounds;}if(detail&&rep&&final!=original)throw runtime_error("repeat mismatch");
 };
 for(int rep=0;rep<3;rep++)run(rep,0,0,true);
 if(rule==3)for(auto action:actions)run(0,action.first,action.second,false);
 out.flush();abl.flush();cout<<"DONE rule "<<rule<<" qi "<<qi<<" actions "<<actions.size()<<endl;
 }
 }
 }catch(exception&e){cerr<<e.what()<<endl;return 2;}return 0;}
