#include <bits/stdc++.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
using namespace std;using U=uint32_t;const int N=10000000,P=3333334;const int NC=23;
template<class T>T* mm(string p){int f=open(p.c_str(),O_RDONLY);if(f<0)throw runtime_error(p);struct stat s;fstat(f,&s);auto v=(T*)mmap(0,s.st_size,PROT_READ,MAP_SHARED,f,0);close(f);return v;}
struct Wave{vector<U>p,pa;};struct V{float s;U id;};bool better(V a,V b){return a.s>b.s||(a.s==b.s&&a.id<b.id);}
float score(const float*x,const float*q){float v[32]={};for(int b=0;b<200;b+=32)for(int j=0;j<min(32,200-b);j++)v[j]+=x[b+j]*q[b+j];for(int o:{16,8,4,2,1})for(int j=0;j<32-o;j++)v[j]+=v[j+o];return v[0];}
int main(int argc,char**argv){string root="/home/kec23008/hbf-blockgraph-2026-11-24/",src="/dev/shm/hbf-page-paths-10k-v21-20261207/";auto g=mm<U>(root+"graph.u32"),inv=mm<U>(root+"inverse.u32"),order=mm<U>(root+"order.u32");auto x=mm<float>("/dev/shm/hbf_gemm25m_base.f32"),qs=mm<float>(src+"queries.f32");ifstream f(src+"paths.bin",ios::binary);auto get=[&](){U v;f.read((char*)&v,4);return v;};vector<vector<Wave>>tr(10000);for(int qi=0;qi<10000;qi++){if(get()!=qi)abort();int nw=get();for(int r=0;r<nw;r++){int np=get(),na=get();Wave w;w.p.resize(np);w.pa.resize(na);f.read((char*)w.p.data(),np*4);f.read((char*)w.pa.data(),na*4);tr[qi].push_back(move(w));}}
 int count=argc>1?atoi(argv[1]):10000;atomic<int>done{0};atomic<long long>targets{0},records{0};ofstream answers("replayed_answers.jsonl"),summary("query_stats.jsonl");
#pragma omp parallel num_threads(8)
 {int tid=omp_get_thread_num();ofstream out("features-"+to_string(tid)+".bin",ios::binary);vector<int>seen(P);
#pragma omp for schedule(dynamic,1)
 for(int qi=0;qi<count;qi++){fill(seen.begin(),seen.end(),0);vector<V>front;unordered_set<U>expanded;long long qt=0,qr=0;int nb=0;
 for(int r=0;r<(int)tr[qi].size();r++){auto&w=tr[qi][r];if(r){vector<U>expected;for(auto v:front)if(!expanded.count(v.id)&&expected.size()<64)expected.push_back(v.id);if(expected!=w.pa){cerr<<"BAD_PARENTS "<<qi<<" "<<r<<endl;abort();}for(U id:expected)expanded.insert(id);}
  vector<V>old=front;int oldun=0;for(auto v:old)oldun+=!expanded.count(v.id);float old10=old.size()>=10?old[9].s:0,old64=old.size()>=64?old[63].s:0;
  unordered_set<U>next; if(r+1<(int)tr[qi].size())next.insert(tr[qi][r+1].pa.begin(),tr[qi][r+1].pa.end());
  for(U p:w.p)seen[p]=r+1;V wavebest{-INFINITY,UINT_MAX};int np=w.p.size(),bcount=(np+1023)/1024;
  for(int start=0,bi=0;start<np;start+=1024,bi++){int end=min(np,start+1024);vector<V>fresh;unordered_set<U>newids;for(int k=start;k<end;k++)for(int j=0;j<3;j++){int loc=w.p[k]*3+j;if(loc>=N)continue;U id=order[loc];fresh.push_back({score(x+(size_t)id*200,qs+(size_t)qi*200),id});newids.insert(id);qt+=next.count(id);}
   vector<V>sorted=fresh;sort(sorted.begin(),sorted.end(),better);V best=sorted[0];bool fire=better(best,wavebest)&&best.s>old10; if(better(best,wavebest))wavebest=best;
   front.insert(front.end(),fresh.begin(),fresh.end());int nk=min(128,(int)front.size());partial_sort(front.begin(),front.begin()+nk,front.end(),better);front.resize(nk);
   int rank=0;for(auto v:front){if(expanded.count(v.id))continue;if(++rank>64)break;if(!newids.count(v.id))continue;
    U pg=inv[v.id]/3;vector<U>dest;for(int j=0;j<64;j++)dest.push_back(inv[g[(size_t)v.id*64+j]]/3);sort(dest.begin(),dest.end());dest.erase(unique(dest.begin(),dest.end()),dest.end());int novel=0,prev=0,cur=0;for(U p:dest){novel+=seen[p]==0;prev+=seen[p]>0&&seen[p]<r+1;cur+=seen[p]==r+1;}
    float pgmax=-INFINITY;int topcount=0;int off=(lower_bound(w.p.begin()+start,w.p.begin()+end,pg)-(w.p.begin()+start))*3;for(int j=off;j<min(off+3,(int)fresh.size());j++)pgmax=max(pgmax,fresh[j].s);for(auto z:front)if(inv[z.id]/3==pg)++topcount;
    int oldrank=lower_bound(old.begin(),old.end(),v,better)-old.begin()+1;int brank=lower_bound(sorted.begin(),sorted.end(),v,better)-sorted.begin()+1;
    float row[NC]={(float)qi,(float)r,(float)bi,(float)v.id,(float)next.count(v.id),(float)(fire&&v.id==best.id),(float)(end<np),(float)rank,v.s,v.s-old10,v.s-old64,(float)oldrank,(float)end/np,(float)(np-end),(float)novel,(float)prev,(float)cur,(float)dest.size(),v.s-pgmax,(float)topcount,(float)brank,(float)oldun,(float)bcount};out.write((char*)row,sizeof(row));qr++;
   }nb++;
  }
 }
 for(auto v:front)if(!expanded.count(v.id)){cerr<<"BAD_END "<<qi<<endl;abort();}
#pragma omp critical
 {answers<<"{\"query\":"<<qi<<",\"ids\":[";for(int j=0;j<10;j++)answers<<(j?",":"")<<front[j].id;answers<<"]}\n";summary<<"{\"query\":"<<qi<<",\"fresh_next_parents\":"<<qt<<",\"candidate_records\":"<<qr<<",\"score_batches\":"<<nb<<"}\n";}
 targets+=qt;records+=qr;if(++done%500==0)cerr<<"DONE "<<done<<endl;
 }
 }
 cerr<<"PASS queries="<<count<<" targets="<<targets<<" rows="<<records<<endl;
}
