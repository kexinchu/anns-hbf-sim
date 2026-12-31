#pragma once
#include "gpu_ftl.hpp"
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace sg3 {
// ABI shared with the CUDA producer. Only the simulated controller runs
// here. Consumer/producer counters are monotonically increasing, modulo
// indexing applies to the CQ storage alone. No host-side slot allocation.
class Mailbox {
    using W=gpu_ftl::u32;
    static constexpr W G=gpu_ftl::slot_pages, Q=gpu_ftl::credit_limit;
    static constexpr W B=gpu_ftl::bell_pages, bell_count=G/B;
    static constexpr W sq=1024, door=sq+8*G, cq=door+4*bell_count, words=cq+4*Q;
    W* data=nullptr;
    static_assert(std::atomic_ref<W>::is_always_lock_free);
    W load(W i) const {return std::atomic_ref<W>(data[i]).load(std::memory_order_acquire);}
    void store(W i,W value) {std::atomic_ref<W>(data[i]).store(value,std::memory_order_release);}
    void wait(W offset,W target) const {
        if(load(2))throw std::runtime_error("CUDA mailbox error");
        if(load(offset)>=target)return;
        auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        do {
            if(load(2))throw std::runtime_error("CUDA mailbox rejected completion");
            if(std::chrono::steady_clock::now()>until)
                throw std::runtime_error("CUDA mailbox timeout at "+std::to_string(offset)+" waiting for "+std::to_string(target));
            std::this_thread::yield();
        } while(load(offset)<target);
    }
public:
    explicit Mailbox(const std::filesystem::path& path) {
        if(std::filesystem::file_size(path)!=words*sizeof(W))throw std::runtime_error("bad CUDA mailbox size");
        int fd=::open(path.c_str(),O_RDWR);
        if(fd<0)throw std::runtime_error("cannot open CUDA mailbox");
        auto p=mmap(nullptr,words*sizeof(W),PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        ::close(fd);
        if(p==MAP_FAILED)throw std::runtime_error("mmap failed");
        data=static_cast<W*>(p);
    }
    Mailbox(const Mailbox&)=delete;
    Mailbox& operator=(const Mailbox&)=delete;
    ~Mailbox(){if(data)munmap(data,words*sizeof(W));}
    gpu_ftl::PageCommand read(W epoch,W offset,W n,W ordinal) {
        if(ordinal>=Q)wait(1,ordinal-Q+1); // ACKs consumed by the GPU
        W slot=(epoch-1)%2;
        if(offset%B==0){
            W idx=door+2*(slot*bell_count+offset/B);
            wait(idx+1,epoch);
            if(load(idx+1)!=epoch || load(idx)!=std::min(n,offset+B))
                throw std::runtime_error("stale or incomplete SQ doorbell");
        }
        auto p=data+sq+4*(slot*G+offset);
        return {p[0],p[1],p[2],p[3]};
    }
    void ack(W count,const gpu_ftl::Completion& c) {
        if(count>=Q)wait(1,count-Q+1);
        auto p=data+cq+4*(count%Q);
        p[0]=c.ordinal;p[1]=c.destination;p[2]=c.epoch;p[3]=c.status;
        store(0,count+1);
    }
    void ready(W epoch) const {wait(4+(epoch-1)%2,epoch);}
    void scored(W epoch) {store(6+(epoch-1)%2,epoch);}
    void drain(W n) const {wait(1,n);wait(8,32);}
};
} // namespace sg3
