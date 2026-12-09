#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
static inline float dist(const float* x,const float* q,int d){float s=0;for(int j=0;j<d;j++){float a=x[j]-q[j];s+=a*a;}return s;}
extern "C" void sparse_q(const float* x,const float* q,const uint8_t* mask,float* out,int n,int b,int d){
 for(int k=0;k<b;k++) for(int i=0;i<n;i++) if(mask[k*n+i]) out[k*n+i]=dist(x+i*d,q+k*d,d);
}
extern "C" void sparse_v(const float* x,const float* q,const uint8_t* mask,float* out,int n,int b,int d){
 for(int i=0;i<n;i++) for(int k=0;k<b;k++) if(mask[k*n+i]) out[k*n+i]=dist(x+i*d,q+k*d,d);
}
extern "C" void compact_q(const float* x,const float* q,const uint8_t* mask,float* out,int n,int b,int d){
 std::vector<int> ids;std::vector<float> buf;
 for(int k=0;k<b;k++){ids.clear();for(int i=0;i<n;i++)if(mask[k*n+i])ids.push_back(i);buf.resize(ids.size()*d);
  for(size_t j=0;j<ids.size();j++)std::memcpy(buf.data()+j*d,x+ids[j]*d,d*sizeof(float));
  for(size_t j=0;j<ids.size();j++)out[k*n+ids[j]]=dist(buf.data()+j*d,q+k*d,d);
 }
}
extern "C" void dense(const float* x,const float* q,float* out,int n,int b,int d){
 for(int k=0;k<b;k++)for(int i=0;i<n;i++)out[k*n+i]=dist(x+i*d,q+k*d,d);
}
extern "C" void indexed_q(const float* x,const float* q,const int64_t* ids,float* out,int r,int b,int d){
 for(int k=0;k<b;k++)for(int i=0;i<r;i++)out[k*r+i]=dist(x+ids[k*r+i]*d,q+k*d,d);
}
