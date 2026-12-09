#include "backend.cu"
struct TraceWave {std::vector<U> pages,parents;};
void put(std::ofstream&f,U x){f.write((char*)&x,4);}
int main(){try{
 gpu_mode(0);gpu_create_slots(1);std::ofstream trace("paths.bin",std::ios::binary),out("answers.jsonl");
 for(int qi=0;qi<10176;qi++){
  auto w=gpu_begin(qi,0);std::vector<TraceWave>ww;int np=0;
  while(!w.done){
   TraceWave v;v.pages.resize(w.n);if(w.n)gpu_pages(v.pages.data());int nc=c->h->nchosen;v.parents.resize(nc);if(nc)CK(cudaMemcpy(v.parents.data(),c->a.chosen,nc*4,cudaMemcpyDeviceToHost));
   std::sort(v.pages.begin(),v.pages.end());if(std::adjacent_find(v.pages.begin(),v.pages.end())!=v.pages.end())throw runtime_error("duplicate page");
   for(int j=0;j<w.n;j+=1024)gpu_take(v.pages.data()+j,std::min(1024,w.n-j));
   if(w.n)gpu_finalize();np+=w.n;ww.push_back(std::move(v));w=gpu_next();
  }
  K keys[10];CK(cudaMemcpy(keys,c->a.front,80,cudaMemcpyDeviceToHost));
  put(trace,qi);put(trace,ww.size());for(auto&v:ww){put(trace,v.pages.size());put(trace,v.parents.size());for(U x:v.pages)put(trace,x);for(U x:v.parents)put(trace,x);}
  out<<"{\"query\":"<<qi<<",\"pages\":"<<np<<",\"rounds\":"<<ww.size()<<",\"ids\":[";for(int i=0;i<10;i++)out<<(i?",":"")<<U(~keys[i]);out<<"]}\n";
  if(qi%100==99){trace.flush();out.flush();std::cout<<"DONE "<<qi+1<<std::endl;}
 }
 std::cout<<"TRACE_COMPLETE"<<std::endl;
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 2;}}
