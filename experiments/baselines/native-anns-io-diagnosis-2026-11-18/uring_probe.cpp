#define _GNU_SOURCE
#include "raw_uring.hpp"
#include <fcntl.h>
#include <cstdlib>
#include <cstdio>
int main(){
 char path[]="/tmp/anns-uring-probe-XXXXXX";int f=mkstemp(path);void*b=nullptr;posix_memalign(&b,4096,8192);auto*p=static_cast<unsigned char*>(b);for(int i=0;i<8192;++i)p[i]=i%251;
 if(f<0||!b||write(f,b,8192)!=8192){perror("fixture");return 2;}close(f);f=open(path,O_RDONLY|O_DIRECT);unlink(path);
 try{RawUring r;r.initialize(2);std::memset(b,0,8192);r.add(0,f,b,4096,0);r.add(1,f,p+4096,4096,4096);if(r.submit(2)!=2)throw std::runtime_error("submit");int n=0;while(n<2){if(r.wait_one()<0)throw std::runtime_error("wait");uint64_t tag;int result;while(r.pop(tag,result)){if(result!=4096)throw std::runtime_error("completion");++n;}}for(int i=0;i<8192;++i)if(p[i]!=i%251)throw std::runtime_error("data mismatch");printf("{\"complete\":true,\"two_async_reads\":true,\"ring_depth\":%u}\n",r.depth);close(f);free(b);return 0;}
 catch(const std::exception&e){int err=errno;fprintf(stderr,"{\"complete\":false,\"error\":\"%s\",\"errno\":%d}\n",e.what(),err);close(f);free(b);return 1;}
}
