#include "backend.cu"
#include <random>
int main(){try{
 gpu_create();ofstream out("merge_bench.jsonl");out<<setprecision(12);
 map<int,Merge*>serial,pure;
 auto measure=[&](Merge*m){vector<double>us;for(int rep=-3;rep<9;rep++){
  m->g->launch(c->st);CK(cudaEventSynchronize(m->e[1]));
  if(rep>=0)us.push_back(dtime(m->e[0],m->e[1]));}return us;};
 auto verify=[&](const vector<K>&expected){vector<K>got(128);CK(cudaMemcpy(got.data(),c->a.front,1024,cudaMemcpyDeviceToHost));if(got!=expected)throw runtime_error("exact full128 merge mismatch");};
 for(int qi=48;qi<52;qi++)for(int k:{0,4}){auto w=gpu_begin(qi,k);int wave=0;
  while(!w.done){if(w.n){gpu_take(nullptr,w.n);int n=128+3*w.n,cap=256;while(cap<n)cap*=2;
   vector<K>expected(n);CK(cudaMemcpy(expected.data(),c->a.keys,n*8,cudaMemcpyDeviceToHost));sort(expected.begin(),expected.end(),greater<K>());expected.resize(128);
   if(!serial.count(cap))serial[cap]=new Merge(c->a,cap,c->st,c->actual,c->s1,c->s2,false);
   set_merge_size<<<1,1,0,c->st>>>(c->actual,n);
   if(!pure.count(cap))pure[cap]=new Merge(c->a,cap,c->st,c->actual,c->s1,c->s2,true,false);
   auto f=measure(serial[cap]);verify(expected);auto r=measure(pure[cap]);verify(expected);auto h=measure(c->merges.at(cap));verify(expected);
   out<<"{\"query\":"<<qi<<",\"k\":"<<k<<",\"wave\":"<<wave++<<",\"pages\":"<<w.n<<",\"keys\":"<<n<<",\"faiss_us\":[";
   for(int j=0;j<9;j++)out<<(j?",":"")<<f[j];out<<"],\"radix_us\":[";for(int j=0;j<9;j++)out<<(j?",":"")<<r[j];out<<"],\"hybrid_us\":[";for(int j=0;j<9;j++)out<<(j?",":"")<<h[j];out<<"],\"full128_equal_CPU\":true}\n";out.flush();
   gpu_finalize();}w=gpu_next();}
 }
 // Adversarial lengths and score ties; no dependence on ANN recall as a test.
 mt19937_64 gen(20261204);int tests=0;
 for(int n:{128,140,256,1023,1024,1025,4096,32769,98432})for(int mode=0;mode<3;mode++){
  vector<K>keys(n);for(int i=0;i<n;i++)keys[i]=mode==0?gen():(mode==1?(K(0x80000000u)<<32)|U(~U(i)):0);
  auto expected=keys;sort(expected.begin(),expected.end(),greater<K>());expected.resize(128);
  CK(cudaMemcpy(c->a.keys,keys.data(),n*8,cudaMemcpyHostToDevice));int cap=256;while(cap<n)cap*=2;
  set_merge_size<<<1,1,0,c->st>>>(c->actual,n);c->merges.at(cap)->g->launch(c->st);CK(cudaStreamSynchronize(c->st));verify(expected);tests++;
 }
 ofstream audit("merge_unit_audit.json");audit<<"{\"random_tie_empty_boundary_cases\":"<<tests<<",\"all_exact_full128\":true}\n";
}catch(const exception&e){cerr<<e.what()<<endl;return 2;}}
