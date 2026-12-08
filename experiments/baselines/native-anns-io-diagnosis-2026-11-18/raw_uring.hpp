#pragma once
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <system_error>
#include <cstdlib>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <algorithm>
class RawUring {
 int fd_=-1;void*sq_=MAP_FAILED;void*cq_=MAP_FAILED;void*sqes_=MAP_FAILED;
 size_t sq_size_=0,cq_size_=0,sqes_size_=0;bool single_=false;
 unsigned *sq_head_=nullptr,*sq_tail_=nullptr,*sq_mask_=nullptr,*sq_array_=nullptr;
 unsigned *cq_head_=nullptr,*cq_tail_=nullptr,*cq_mask_=nullptr;
 io_uring_sqe*entries_=nullptr;io_uring_cqe*completions_=nullptr;
 unsigned tail_=0;
 bool files_registered_=false,buffers_registered_=false;
 int registration(unsigned opcode,const void*arg,unsigned nr){int rc;do{rc=int(syscall(__NR_io_uring_register,fd_,opcode,arg,nr));}while(rc<0&&errno==EINTR);return rc;}
 public:
 unsigned depth=0,cq_depth=0;
 uint64_t mapped_bytes()const{return sq_size_+(single_?0:cq_size_)+sqes_size_;}
 uint64_t mapped_page_bytes()const{uint64_t p=uint64_t(sysconf(_SC_PAGESIZE));auto round=[p](uint64_t n){return (n+p-1)/p*p;};return round(sq_size_)+(single_?0:round(cq_size_))+round(sqes_size_);}
 bool fixed_files()const{return files_registered_;}
 bool fixed_buffers()const{return buffers_registered_;}
 void register_file(int fd){if(registration(IORING_REGISTER_FILES,&fd,1)<0)throw std::system_error(errno,std::generic_category(),"register files");files_registered_=true;}
 void register_buffers(const iovec*vec,unsigned n){if(registration(IORING_REGISTER_BUFFERS,vec,n)<0)throw std::system_error(errno,std::generic_category(),"register buffers");buffers_registered_=true;}
 RawUring()=default;RawUring(const RawUring&)=delete;RawUring&operator=(const RawUring&)=delete;
 ~RawUring(){
  // Caller must drain every submitted operation before destruction. Never free
  // registered payload while the kernel still holds a registration reference.
  if(buffers_registered_&&registration(IORING_UNREGISTER_BUFFERS,nullptr,0)<0)std::abort();
  if(files_registered_&&registration(IORING_UNREGISTER_FILES,nullptr,0)<0)std::abort();
  if(fd_>=0)::close(fd_);if(sqes_!=MAP_FAILED)munmap(sqes_,sqes_size_);if(cq_!=MAP_FAILED&&!single_)munmap(cq_,cq_size_);if(sq_!=MAP_FAILED)munmap(sq_,sq_size_);}
 void initialize(unsigned requested){
  io_uring_params p{};fd_=int(syscall(__NR_io_uring_setup,requested,&p));if(fd_<0)throw std::runtime_error("io_uring_setup");
  sq_size_=p.sq_off.array+p.sq_entries*sizeof(unsigned);cq_size_=p.cq_off.cqes+p.cq_entries*sizeof(io_uring_cqe);
  single_=p.features&IORING_FEAT_SINGLE_MMAP;if(single_)sq_size_=cq_size_=std::max(sq_size_,cq_size_);
  sq_=mmap(nullptr,sq_size_,PROT_READ|PROT_WRITE,MAP_SHARED,fd_,IORING_OFF_SQ_RING);if(sq_==MAP_FAILED)throw std::runtime_error("mmap SQ");
  cq_=single_?sq_:mmap(nullptr,cq_size_,PROT_READ|PROT_WRITE,MAP_SHARED,fd_,IORING_OFF_CQ_RING);if(cq_==MAP_FAILED)throw std::runtime_error("mmap CQ");
  sqes_size_=p.sq_entries*sizeof(io_uring_sqe);sqes_=mmap(nullptr,sqes_size_,PROT_READ|PROT_WRITE,MAP_SHARED,fd_,IORING_OFF_SQES);if(sqes_==MAP_FAILED)throw std::runtime_error("mmap SQEs");
  auto*s=static_cast<char*>(sq_);auto*c=static_cast<char*>(cq_);
  sq_head_=reinterpret_cast<unsigned*>(s+p.sq_off.head);sq_tail_=reinterpret_cast<unsigned*>(s+p.sq_off.tail);sq_mask_=reinterpret_cast<unsigned*>(s+p.sq_off.ring_mask);sq_array_=reinterpret_cast<unsigned*>(s+p.sq_off.array);
  cq_head_=reinterpret_cast<unsigned*>(c+p.cq_off.head);cq_tail_=reinterpret_cast<unsigned*>(c+p.cq_off.tail);cq_mask_=reinterpret_cast<unsigned*>(c+p.cq_off.ring_mask);completions_=reinterpret_cast<io_uring_cqe*>(c+p.cq_off.cqes);
  entries_=static_cast<io_uring_sqe*>(sqes_);tail_=__atomic_load_n(sq_tail_,__ATOMIC_ACQUIRE);depth=p.sq_entries;cq_depth=p.cq_entries;
 }
 void add(unsigned tag,int fd,void*buffer,unsigned bytes,uint64_t offset){
  unsigned head=__atomic_load_n(sq_head_,__ATOMIC_ACQUIRE);if(tail_-head>=depth)throw std::runtime_error("SQ full");
  unsigned i=tail_&*sq_mask_;auto&e=entries_[i];std::memset(&e,0,sizeof(e));e.opcode=buffers_registered_?IORING_OP_READ_FIXED:IORING_OP_READ;e.fd=files_registered_?0:fd;if(files_registered_)e.flags|=IOSQE_FIXED_FILE;if(buffers_registered_)e.buf_index=tag;e.off=offset;e.addr=reinterpret_cast<uint64_t>(buffer);e.len=bytes;e.user_data=tag;sq_array_[i]=i;++tail_;
 }
 int submit(unsigned n){
  __atomic_store_n(sq_tail_,tail_,__ATOMIC_RELEASE);
  unsigned done=0;while(done<n){int r=int(syscall(__NR_io_uring_enter,fd_,n-done,0,0,nullptr,0));if(r<0){if(errno==EINTR)continue;return -1;}if(r==0){errno=EIO;return -1;}done+=unsigned(r);}return int(done);
 }
 int wait_one(){for(;;){int r=int(syscall(__NR_io_uring_enter,fd_,0,1,IORING_ENTER_GETEVENTS,nullptr,0));if(r<0&&errno==EINTR)continue;return r;}}
 bool pop(uint64_t&tag,int&result){
  unsigned head=__atomic_load_n(cq_head_,__ATOMIC_RELAXED);unsigned tail=__atomic_load_n(cq_tail_,__ATOMIC_ACQUIRE);if(head==tail)return false;
  const auto&e=completions_[head&*cq_mask_];tag=e.user_data;result=e.res;__atomic_store_n(cq_head_,head+1,__ATOMIC_RELEASE);return true;
 }
};
